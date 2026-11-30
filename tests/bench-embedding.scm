;;; tests/bench-embedding.scm
;;;
;;; Wall-clock times and memory of an embedding lookup, forward and
;;; forward with backward, as a gather by index and as the product of a
;;; one-hot matrix with the table; and of a gather and a reduction by index
;;; that run as generated crunch kernels, against the Scheme loops they
;;; replace.
;;;
;;; Every program is compiled to a replay plan once and then replayed; the
;;; time is the median of the replays after the first.  Memory is given as
;;; the bytes of the program's constants that differ between the two forms
;;; (the indices or the one-hot matrix) and the bytes of the plan's buffer
;;; pool.  Products run on the crunch BLAS backend (make-crunch-blas-backend
;;; of array-morphisms-crunch-conv-backend).
;;;
;;; Usage: csc -O3 bench-embedding.scm -o bench-embedding && ./bench-embedding

(import scheme (chicken base) (chicken format) (chicken file) (chicken sort) (scheme time)
        (only srfi-1 iota list-tabulate)
        srfi-4
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-realization
        array-morphisms-context
        array-morphisms-blas-exec
        array-morphisms-segop
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-crunch-conv-backend
        array-morphisms-crunch-codegen)

(register-blas-backend! (make-crunch-blas-backend))
(crunch-codegen-cache-directory (create-temporary-directory))
(register-crunch-codegen-backend!)

(define D 64)

;; A f32 array of the given shape with smooth values.
(define (smooth shape seed)
  (let* ((n (fold-size shape)) (v (make-f32vector n 0.0)))
    (do ((i 0 (+ i 1))) ((= i n) (make-morphism v (list->vector shape) 'f32))
      (f32vector-set! v i (* 0.5 (sin (+ seed (* 0.37 i))))))))

(define (fold-size shape) (apply * shape))

;; n indices in [0, v), spread over the range.
(define (index-vector n v seed)
  (let ((ids (make-s32vector n 0)))
    (do ((i 0 (+ i 1))) ((= i n) ids)
      (s32vector-set! ids i (modulo (+ (* 7919 i) (* 104729 seed) (quotient i 5)) v)))))

;; The one-hot matrix [n, v] of ids.
(define (one-hot ids v)
  (let* ((n (s32vector-length ids)) (x (make-f32vector (* n v) 0.0)))
    (do ((i 0 (+ i 1))) ((= i n) (make-morphism x (vector n v) 'f32))
      (f32vector-set! x (+ (* i v) (s32vector-ref ids i)) 1.0))))

;; Compiles the program prog (a forward program or a joint gradient
;; program) and replays it reps times; returns the median time of a replay
;; in milliseconds and the bytes of the plan's buffer pool.
(define (time-program prog reps)
  (let* ((ctx (make-morphism-context))
         (run (lambda ()
                (ssa-realize/ctx ctx prog)
                (unless (eq? (context-mode ctx) 'replay) (finalize-context! ctx))
                (reset-context! ctx))))
    (run)
    (run)
    (let* ((times (list-tabulate reps
                                 (lambda (k)
                                   (let ((t0 (current-jiffy)))
                                     (run)
                                     (/ (* 1000.0 (- (current-jiffy) t0)) (jiffies-per-second))))))
           (sorted (sort times <)))
      (values (list-ref sorted (quotient reps 2))
              (cdr (assq 'bytes (context-stats ctx)))))))

;; The forward program of (lookup table) and the joint program of the
;; gradient of sum(lookup(table) * C) with respect to the table.
(define (programs table lookup C)
  (let* ((fwd   (morphism-to-ssa (list (lookup (am:make-var table #f)))))
         (loss  (am:var-sum (am:var* (lookup (am:make-var table #t)) (am:make-var C #f))))
         (lprog (morphism-to-ssa loss))
         (joint (ssa-vjp lprog (list (ssa-constant-id lprog table)) (ssa-loss-binding-val lprog))))
    (values fwd joint)))

(define (mb bytes) (/ bytes 1048576.0))

(define (fmt x) (if (< x 10) (sprintf "~a" (/ (round (* 100 x)) 100)) (sprintf "~a" (round x))))

(printf "embedding lookup, f32, D = ~a; times are medians in ms; memory in MiB~%" D)
(printf "~a~%" "V      N     form     forward  fwd+bwd  constant  pool(fwd+bwd)  tags")

(for-each
 (lambda (vn)
   (let* ((V (car vn)) (N (cadr vn))
          (reps (if (and (= V 32000) (= N 8192)) 5 (if (>= (* V N) 1000000) 9 21)))
          (table (smooth (list V D) 1.0))
          (C (smooth (list N D) 2.0))
          (idv (index-vector N V 3))
          (ids (make-morphism idv (vector N) 's32)))
     (let-values (((fwd joint) (programs table (lambda (t) (am:var-gather t ids)) C)))
       (let-values (((tf pf) (time-program fwd reps))
                    ((tb pb) (time-program joint reps)))
         (printf "~a ~a gather   ~a ~a ~a ~a ~a~%" V N (fmt tf) (fmt tb) (fmt (mb (* 4 N))) (fmt (mb pb))
                 (map car (cdr (assq 'counts (replay-plan-stats joint)))))))
     (let ((X (one-hot idv V)))
       (let-values (((fwd joint) (programs table (lambda (t) (am:var-matmul (am:make-var X #f) t)) C)))
         (let-values (((tf pf) (time-program fwd reps))
                      ((tb pb) (time-program joint reps)))
           (printf "~a ~a one-hot  ~a ~a ~a ~a ~a~%" V N (fmt tf) (fmt tb) (fmt (mb (* 4 N V))) (fmt (mb pb))
                   (map car (cdr (assq 'counts (replay-plan-stats joint))))))))))
 '((10 1152) (10 8192) (300 1152) (300 8192) (32000 1152) (32000 8192)))

;; Gathers and reductions by index outside the rows patterns: the code
;; generator against the Scheme loops.
(printf "~%generated kernels against the Scheme loops (ms, median; 1 and 4 kernel threads)~%")
(for-each
 (lambda (N)
   (let* ((V 300)
          (logits  (smooth (list N V) 4.0))
          (targets (make-morphism (index-vector N V 5) (vector N 1) 's32))
          (pick    (morph-gather-along logits targets -1))
          (cols    (morph-gather logits (make-morphism (index-vector 64 V 6) (vector 64) 's32) axis: 1))
          (rbi-max (morph-reduce-by-index 'max (smooth (list V D) 7.0)
                                          (make-morphism (index-vector N V 8) (vector N) 's32)
                                          (smooth (list N D) 9.0)))
          (cases   `(("gather-along [N,300] -> [N,1]" . ,pick)
                     ("gather axis 1, 64 columns" . ,cols)
                     ("reduce-by-index max [N,64] -> [300,64]" . ,rbi-max))))
     (for-each
      (lambda (c)
        (let ((prog (lambda () (morphism-to-ssa (list (am:make-var (cdr c) #f))))))
          (let-values (((ts _) (parameterize ((crunch-codegen #f)) (time-program (prog) 21)))
                       ((t1 _) (parameterize ((crunch-codegen-threads 1)) (time-program (prog) 21)))
                       ((t4 _) (parameterize ((crunch-codegen-threads 4)) (time-program (prog) 21))))
            (printf "N ~a  ~a: scheme ~a, crunch ~a, crunch x4 ~a~%" N (car c) (fmt ts) (fmt t1) (fmt t4)))))
      cases)))
 '(1152 8192))

(printf "~%crunch-codegen stats: ~a~%" (crunch-codegen-stats))
