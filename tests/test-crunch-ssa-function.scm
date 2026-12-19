;;; tests/test-crunch-ssa-function.scm
;;; Compiled SSA functions (array-morphisms-function) with the crunch BLAS
;;; and element-wise backends and the code generator registered, under the
;;; fusion policy all.
;;;
;;; An SSA function replaces the program constants of its arguments on
;;; every call.  These tests check that the kernels the crunch backends and
;;; the code generator select read the rebound values rather than values
;;; fixed when the plan was compiled: every output and gradient of every
;;; call is compared with the same function run with no element-wise
;;; backend, no code generator and no fusion.

(import scheme (chicken base) (chicken file) (chicken format)
        test
        (only srfi-1 iota every any list-tabulate make-list)
        srfi-4
        datatype
        array-morphisms-core
        array-morphisms-realization
        array-morphisms-blas-exec
        array-morphisms-activation-exec
        array-morphisms-segop
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-function
        array-morphisms-crunch-blas-backend
        array-morphisms-crunch-conv-backend
        array-morphisms-crunch-activations
        array-morphisms-crunch-codegen)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Utilities
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define sf-temp-dir (create-temporary-directory))

;; Matrix products run on the crunch BLAS backend throughout; the host
;; reference differs from the backend runs by the element-wise kernels,
;; the code generator and fusion.
(register-blas-backend! (make-crunch-blas-backend))

(define (sf-arr lst shape dtype)
  (morph-from-list (map exact->inexact lst) (list->vector shape) dtype))

(define (sf-seq n scale offset)
  (list-tabulate n (lambda (i) (+ offset (* scale (sin (+ 1.0 (* 0.7 i))))))))

(define (sf-list m)
  (cases array-morphism m
    (concrete-array (data shape strides offset dtype alloc-id batch-axis)
      (map (lambda (i)
             (exact->inexact
              (typed-vector-ref data dtype
                                (multi-to-linear-index (linear-to-multi-index i shape)
                                                       strides offset))))
           (iota (shape-size shape))))
    (else (error "sf-list: not concrete"))))

(define (sf-close? a b tol)
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (sf-arg args name) (cdr (assq name args)))

;; The outputs and gradients of CALLS (a list of argument alists) on a
;; function made by MAKE, as lists of numbers, with the crunch backends
;; and the code generator (BACKENDS? true) or with none, and the tags of
;; the last specialization's plan.
(define (sf-run make calls backends? #!optional (cotangents (lambda (k) '())))
    (register-activation-backend! (if backends? (make-crunch-activation-backend) #f))
  (parameterize ((segop-fusion (if backends? 'all #f))
                 (crunch-codegen backends?)
                 (crunch-codegen-cache-directory sf-temp-dir)
                 (segop-backends (parameterize ((segop-backends (segop-backends)))
                                   (when backends? (register-crunch-codegen-backend!))
                                   (segop-backends))))
    (let* ((f (make))
           (results
            (let loop ((cs calls) (k 0) (acc '()))
              (if (null? cs)
                  (reverse acc)
                  (let-values (((o g) (ssa-function-call f (car cs) cotangents: (cotangents k))))
                    (loop (cdr cs) (+ k 1)
                          (cons (append (map (lambda (e) (cons (car e) (sf-list (cdr e)))) o)
                                        (map (lambda (e) (cons (list 'grad (car e)) (sf-list (cdr e)))) g))
                                acc))))))
           (plan (cdr (assq 'plan (car (ssa-function-stats f))))))
      (register-activation-backend! #f)
      (list results (if plan (map car (cdr (assq 'counts plan))) '())))))

(define (sf-same? a b tol)
  (every (lambda (call-a call-b)
           (every (lambda (ea) (sf-close? (cdr ea) (cdr (assoc (car ea) call-b)) tol)) call-a))
         a b))

(define (sf-codegen? tags)
  (any (lambda (t) (memq t '(segop/codegen-map segop/codegen-red segop/codegen-epilogue))) tags))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Functions under test
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

;; A batched product with a shared matrix, a row broadcast, a scalar
;; argument, element-wise chains, a transposed product and a reduction;
;; with gradients of a loss with respect to w, b and s.
(define (sf-kinds-build args)
  (let* ((x (sf-arg args 'x)) (w (sf-arg args 'w)) (b (sf-arg args 'b)) (s (sf-arg args 's))
         (h (am:var+ (am:var-matmul x w) b))
         (e (am:var-tanh (am:var* h s)))
         (flat (am:var-reshape e '(6 4)))
         (t (am:var-matmul (am:var-transpose flat '(1 0)) flat))
         (r (am:var-sum e '(2)))
         (loss (am:var+ (am:var-mean (am:var* t t)) (am:var-sum (am:var-exp (am:var* r s))))))
    `((loss . ,loss) (t . ,t) (r . ,r))))

(define (sf-kinds-args dtype k)
  `((x . ,(sf-arr (sf-seq 24 1.0 (* 0.1 k)) '(2 3 4) dtype))
    (w . ,(sf-arr (sf-seq 16 0.5 (* -0.2 k)) '(4 4) dtype))
    (b . ,(sf-arr (sf-seq 4 0.3 (* 0.5 k)) '(4) dtype))
    (s . ,(sf-arr (list (+ 0.25 (* 0.25 k))) '(1) dtype))))

;; z = tanh(z w + x), T - 1 iterations under stop-gradient, then a live
;; one; the next z is an output.
(define (sf-recursion-build args)
  (let* ((w (sf-arg args 'w)) (x (sf-arg args 'x))
         (step (lambda (z) (am:var-tanh (am:var+ (am:var-matmul z w) x))))
         (z (am:var-stop-gradient (step (am:var-stop-gradient (step (sf-arg args 'z))))))
         (z-live (step z)))
    `((loss . ,(am:var-mean (am:var* z-live z-live)))
      (z . ,(am:var-stop-gradient z-live)))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Tests
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(test-group "SSA functions on crunch kernels"
  (for-each
   (lambda (dtype tol)
     (let* ((calls (map (lambda (k) (sf-kinds-args dtype k)) '(0 1 2 3)))
            (make (lambda () (make-ssa-function sf-kinds-build wrt: '(w b s) scalar-output: 'loss)))
            (host (sf-run make calls #f))
            (crunch (sf-run make calls #t)))
       (test-assert (sprintf "~a: generated kernels run" dtype) (sf-codegen? (cadr crunch)))
       (test-assert (sprintf "~a: every rebound argument, the scalar included, reaches outputs and gradients"
                             dtype)
         (sf-same? (car host) (car crunch) tol))))
   '(f32 f64) '(1e-4 1e-10))

  (for-each
   (lambda (dtype tol)
     (let* ((calls (map (lambda (k) (sf-kinds-args dtype k)) '(0 1 2)))
            (cot (lambda (k) `((t . ,(sf-arr (sf-seq 16 (+ 1.0 k) 0.0) '(4 4) dtype)))))
            (make (lambda () (make-ssa-function sf-kinds-build wrt: '(w s) cotangents: '(t))))
            (host (sf-run make calls #f cot))
            (crunch (sf-run make calls #t cot)))
       (test-assert (sprintf "~a: rebound cotangents give the host's gradients" dtype)
         (sf-same? (car host) (car crunch) tol))))
   '(f32 f64) '(1e-4 1e-10))

  (for-each
   (lambda (dtype tol)
     ;; The output z of each call is the argument z of the next.
     (let* ((w (sf-arr (sf-seq 16 0.6 0.0) '(4 4) dtype))
            (x (sf-arr (sf-seq 16 0.3 0.1) '(4 4) dtype))
            (run (lambda (backends?)
                                      (register-activation-backend! (if backends? (make-crunch-activation-backend) #f))
                   (parameterize ((segop-fusion (if backends? 'all #f))
                                  (crunch-codegen backends?)
                                  (crunch-codegen-cache-directory sf-temp-dir)
                                  (segop-backends (parameterize ((segop-backends (segop-backends)))
                                                    (when backends? (register-crunch-codegen-backend!))
                                                    (segop-backends))))
                     (let ((f (make-ssa-function sf-recursion-build wrt: '(w) scalar-output: 'loss)))
                       (let loop ((k 0) (z (sf-arr (make-list 16 0.1) '(4 4) dtype)) (acc '()))
                         (if (= k 4)
                             (begin (register-activation-backend! #f)
                                    (reverse acc))
                             (let-values (((o g) (ssa-function-call f `((z . ,z) (w . ,w) (x . ,x)))))
                               (loop (+ k 1) (sf-arg o 'z)
                                     (cons (list (sf-list (sf-arg o 'loss)) (sf-list (sf-arg g 'w))) acc))))))))))
       (test-assert (sprintf "~a: carried outputs and stop-gradient give the host's results" dtype)
         (every (lambda (a b) (and (sf-close? (car a) (car b) tol) (sf-close? (cadr a) (cadr b) tol)))
                (run #f) (run #t)))))
   '(f32 f64) '(1e-4 1e-10)))

(delete-directory sf-temp-dir #t)

(test-exit)
