;;; tests/test-crunch-gather.scm
;;; Gathers and reductions by index run as generated crunch kernels.
;;;
;;; Each program is replayed with the code generator registered and with no
;;; code generator, where the host executors of array-morphisms run it.  The
;;; kernels must give the same values bit for bit, read the indices at every
;;; run, and report out-of-range and non-integral indices as the host does.
;;;
;;; Organisation:
;;;   Group 1 - Gathers
;;;   Group 2 - Reductions by index
;;;   Group 3 - Indices out of range and non-integral indices
;;;   Group 4 - Fusion policies and gradients
;;;   Group 5 - SSA functions with indices as arguments

(import scheme (chicken base) (chicken file) (chicken format) (chicken condition) (chicken string)
        test
        (only srfi-1 iota every fold list-tabulate)
        srfi-4
        datatype
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-structural-ops
        array-morphisms-realization
        array-morphisms-context
        array-morphisms-segop
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-function
        array-morphisms-crunch-codegen)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Helpers
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define gx-dir (create-temporary-directory))

(define (gx-prod lst) (fold * 1 lst))

;; n values of dtype dt: smooth floats, or small integers.
(define (gx-vals n seed dt)
  (map (lambda (i)
         (if (memq dt '(s32 s64))
             (- (modulo (+ (* 7 i) (* 13 seed)) 11) 5)
             (* 1.3 (sin (+ (* 1.37 i) seed)))))
       (iota n)))

(define (gx-arr shape dt seed)
  (morph-from-list (gx-vals (gx-prod shape) seed dt) (list->vector shape) dt))

(define (gx-ids lst shape dt)
  (morph-from-list (if (memq dt '(f32 f64)) (map exact->inexact lst) lst) (list->vector shape) dt))

;; n indices in [0, extent).
(define (gx-idx-list n extent seed)
  (map (lambda (i) (modulo (+ (* 5 i) (* 3 seed) (quotient i 3)) extent)) (iota n)))

;; The elements of m in row-major order of its shape, whatever its layout.
(define (gx-elements m)
  (cases array-morphism (realize m)
    (concrete-array (data shape strides offset dtype _ _)
      (map (lambda (i)
             (typed-vector-ref data dtype
                               (multi-to-linear-index (linear-to-multi-index i shape) strides offset)))
           (iota (shape-size shape))))
    (else (error "gx-elements: not concrete"))))

;; Element i of the buffer of the concrete array m set to x.
(define (gx-poke! m i x)
  (cases array-morphism m
    (concrete-array (data _ _ _ dtype _ _) (typed-vector-set! data dtype i x))
    (else (error "gx-poke!: not concrete"))))

;; The message of the error raised by thunk, or #f when it raises none.
(define (gx-error-message thunk)
  (handle-exceptions e
      (or ((condition-property-accessor 'exn 'message #f) e) "")
    (thunk)
    #f))

(define (gx-mentions? msg text)
  (and (string? msg) (substring-index text msg) #t))

;; Calls thunk with the code generator registered (codegen? true) or with
;; none, under fusion policy policy and with threads kernel threads.
(define (gx-with codegen? thunk #!key (policy #f) (threads #f))
  (parameterize ((segop-fusion policy)
                 (crunch-codegen codegen?)
                 (crunch-codegen-cache-directory gx-dir)
                 (crunch-codegen-threads threads)
                 (segop-backends (parameterize ((segop-backends (segop-backends)))
                                   (when codegen? (register-crunch-codegen-backend!))
                                   (segop-backends))))
    (thunk)))

(define (gx-tags prog)
  (map car (cdr (assq 'counts (replay-plan-stats prog)))))

;; A procedure that runs the program of the morphisms outs on one context
;; and returns the elements of its outputs, and the program.
(define (gx-runner outs)
  (let* ((prog (morphism-to-ssa (map (lambda (m) (am:make-var m #f)) outs)))
         (ctx  (make-morphism-context)))
    (values (lambda ()
              (let ((res (ssa-realize/ctx ctx prog)))
                (unless (eq? (context-mode ctx) 'replay) (finalize-context! ctx))
                (reset-context! ctx)
                (map gx-elements res)))
            prog)))

;; Runs the program of outs three times (trace and two replays); returns
;; (traced replayed replayed-again tags).
(define (gx-replay outs codegen? #!key (policy #f) (threads #f))
  (gx-with codegen?
           (lambda ()
             (let-values (((run prog) (gx-runner outs)))
               (let* ((t (run)) (r1 (run)) (r2 (run)))
                 (list t r1 r2 (gx-tags prog)))))
           policy: policy threads: threads))

;; Tests that the program of outs selects tag with the code generator and
;; gives the values of the host, bit for bit, in every run.
(define (gx-check name outs tag #!key (threads #f))
  (let ((host (gx-replay outs #f))
        (gen  (gx-replay outs #t threads: threads)))
    (test-assert (string-append name ": " (symbol->string tag)) (memq tag (list-ref gen 3)))
    (test-assert (string-append name ": the host does not use " (symbol->string tag))
      (not (memq tag (list-ref host 3))))
    (test-assert (string-append name ": replays equal the host bit for bit")
      (and (equal? (cadr gen) (cadr host)) (equal? (caddr gen) (cadr host))
           (equal? (car gen) (car host))))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 1 - Gathers
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(test-group "gathers as generated kernels"
  (let ((T (gx-arr '(4 6) 'f32 1)))
    (gx-check "axis 1, f32 data, s32 indices"
              (list (morph-gather T (gx-ids (gx-idx-list 6 6 1) '(2 3) 's32) axis: 1))
              'segop/codegen-gather)
    (gx-check "axis -1, f64 data, s64 indices"
              (list (morph-gather (gx-arr '(3 5) 'f64 2) (gx-ids (gx-idx-list 7 5 2) '(7) 's64) axis: -1))
              'segop/codegen-gather)
    (gx-check "axis 1, f32 indices"
              (list (morph-gather T (gx-ids (gx-idx-list 5 6 3) '(5) 'f32) axis: 1))
              'segop/codegen-gather)
    (gx-check "axis 1, f64 indices"
              (list (morph-gather T (gx-ids (gx-idx-list 5 6 4) '(5) 'f64) axis: 1))
              'segop/codegen-gather)
    (gx-check "s32 data, s32 indices"
              (list (morph-gather (gx-arr '(5 4) 's32 3) (gx-ids (gx-idx-list 6 4 5) '(3 2) 's32) axis: 1))
              'segop/codegen-gather)
    (gx-check "batch-dims 1"
              (list (morph-gather (gx-arr '(3 5 2) 'f64 4) (gx-ids (gx-idx-list 12 5 6) '(3 4) 's32)
                                  axis: 1 batch-dims: 1))
              'segop/codegen-gather)
    (gx-check "gather-along the last axis"
              (list (morph-gather-along (gx-arr '(4 5) 'f32 5) (gx-ids (gx-idx-list 4 5 7) '(4 1) 's32) -1))
              'segop/codegen-gather)
    (gx-check "transposed source, axis 0"
              (list (morph-gather (morph-transpose (gx-arr '(6 4) 'f64 6) '(1 0))
                                  (gx-ids (gx-idx-list 5 4 8) '(5) 's32)))
              'segop/codegen-gather)
    (gx-check "mode fill, f32"
              (list (morph-gather T (gx-ids '(0 7 -1 5 6 2) '(6) 's32) axis: 1 mode: 'fill fill: 2.5))
              'segop/codegen-gather)
    (gx-check "mode fill, s32"
              (list (morph-gather (gx-arr '(3 4) 's32 7) (gx-ids '(3 4 -2 0) '(4) 's64)
                                  axis: 1 mode: 'fill fill: -3))
              'segop/codegen-gather)
    (gx-check "mode fill with float indices"
              (list (morph-gather T (gx-ids '(0 9 -1 5) '(4) 'f32) axis: 1 mode: 'fill fill: 0))
              'segop/codegen-gather))
  (gx-check "the embedding case: rows along axis 0"
            (list (morph-gather (gx-arr '(6 4) 'f32 1) (gx-ids '(5 0 3 3 1) '(5) 's32)))
            'segop/codegen-gather)
  (test-assert "without the code generator the embedding case copies rows"
    (memq 'segop/gather-rows
          (list-ref (gx-replay (list (morph-gather (gx-arr '(6 4) 'f32 1) (gx-ids '(5 0 3 3 1) '(5) 's32)))
                               #f)
                    3)))
  ;; enough points to be split across threads
  (let* ((T (gx-arr '(64 300) 'f32 2))
         (outs (list (morph-gather T (gx-ids (gx-idx-list 2000 300 9) '(2000) 's32) axis: 1)))
         (host (gx-replay outs #f))
         (one  (gx-replay outs #t threads: 1))
         (four (gx-replay outs #t threads: 4)))
    (test-assert "4 threads equal 1 thread and the host"
      (and (memq 'segop/codegen-gather (list-ref four 3))
           (equal? (cadr four) (cadr one)) (equal? (cadr one) (cadr host))))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 2 - Reductions by index
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(test-group "reductions by index as generated kernels"
  (let ((dups (gx-ids '(1 1 4 0 1) '(5) 's32)))
    (gx-check "+ along axis 1 with duplicates"
              (list (morph-reduce-by-index '+ (gx-arr '(4 6) 'f64 1) dups (gx-arr '(4 5) 'f64 2) axis: 1))
              'segop/codegen-reduce-by-index)
    (gx-check "* into a transposed dest"
              (list (morph-reduce-by-index '* (morph-transpose (gx-arr '(3 6) 'f64 3) '(1 0)) dups
                                           (gx-arr '(5 3) 'f64 4)))
              'segop/codegen-reduce-by-index)
    (gx-check "max, f32"
              (list (morph-reduce-by-index 'max (gx-arr '(6 4) 'f32 5) dups (gx-arr '(5 4) 'f32 6)))
              'segop/codegen-reduce-by-index)
    (gx-check "min, f32 indices"
              (list (morph-reduce-by-index 'min (gx-arr '(6 4) 'f32 7) (gx-ids '(1 1 4 0 1) '(5) 'f32)
                                           (gx-arr '(5 4) 'f32 8)))
              'segop/codegen-reduce-by-index)
    (gx-check "+ along, s64 indices"
              (list (morph-reduce-by-index-along '+ (gx-arr '(3 5) 'f32 9) (gx-ids (gx-idx-list 12 5 1) '(3 4) 's64)
                                                 (gx-arr '(3 4) 'f32 10) 1))
              'segop/codegen-reduce-by-index)
    (gx-check "mode skip"
              (list (morph-reduce-by-index '+ (gx-arr '(4 6) 'f64 11) (gx-ids '(9 1 -2 5 1) '(5) 's32)
                                           (gx-arr '(4 5) 'f64 12) axis: 1 mode: 'skip))
              'segop/codegen-reduce-by-index)
    (gx-check "s32 dest"
              (list (morph-reduce-by-index '+ (gx-arr '(3 6) 's32 13) dups (gx-arr '(3 5) 's32 14) axis: 1))
              'segop/codegen-reduce-by-index)
    (gx-check "batch-dims 1, max"
              (list (morph-reduce-by-index 'max (gx-arr '(3 5 2) 'f64 15) (gx-ids (gx-idx-list 12 5 3) '(3 4) 's32)
                                           (gx-arr '(3 4 2) 'f64 16) axis: 1 batch-dims: 1))
              'segop/codegen-reduce-by-index))
  ;; Values of very different sizes into one f32 element: every step
  ;; rounds to single precision, so the four ones are lost against 1e8
  ;; and element 0 ends at 0.25, where a double sum would give 4.25.
  (let* ((vals (morph-from-list (list 1.0e8 1.0 1.0 1.0 1.0 -1.0e8 0.25 0.25) #(1 8) 'f32))
         (dest (morph-from-list (list 0.0 0.0) #(1 2) 'f32))
         (outs (list (morph-reduce-by-index '+ dest (gx-ids '(0 0 0 0 0 0 0 1) '(8) 's32) vals axis: 1)))
         (gen  (gx-replay outs #t)))
    (gx-check "f32 rounding after every step" outs 'segop/codegen-reduce-by-index)
    (test "f32 sums round at every step" '((0.25 0.25)) (cadr gen)))
  (let ((outs (list (morph-reduce-by-index '+ (gx-arr '(6 4) 'f32 1) (gx-ids '(5 0 3 3 1) '(5) 's32)
                                           (gx-arr '(5 4) 'f32 2)))))
    (gx-check "the embedding gradient case: + of rows" outs 'segop/codegen-reduce-by-index)
    (test-assert "without the code generator the embedding gradient adds rows"
      (memq 'segop/reduce-by-index-rows (list-ref (gx-replay outs #f) 3)))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 3 - Indices out of range and non-integral indices
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

;; The message of the error of the replay of the program of (make ids)
;; after element 1 of ids is set to x, with the code generator (codegen?
;; true) or with none, and the program's tags; the message is #f and the
;; values are given when the replay raises no error.
(define (gx-replay-after-poke make ids x codegen?)
  (gx-with codegen?
           (lambda ()
             (let-values (((run prog) (gx-runner (list (make ids)))))
               (run)
               (run)
               (gx-poke! ids 1 x)
               (let* ((vals #f)
                      (msg (gx-error-message (lambda () (set! vals (run))))))
                 (list msg vals (gx-tags prog)))))))

(test-group "indices out of range and non-integral indices"
  (let* ((T (gx-arr '(4 6) 'f32 1))
         (gather (lambda (ids) (morph-gather T ids axis: 1)))
         (fill   (lambda (ids) (morph-gather T ids axis: 1 mode: 'fill fill: 1.5)))
         (rbi    (lambda (ids) (morph-reduce-by-index '+ (gx-arr '(4 6) 'f64 2) ids (gx-arr '(4 3) 'f64 3) axis: 1)))
         (skip   (lambda (ids) (morph-reduce-by-index '+ (gx-arr '(4 6) 'f64 2) ids (gx-arr '(4 3) 'f64 3)
                                                      axis: 1 mode: 'skip)))
         (run    (lambda (make dt x codegen?)
                   (gx-replay-after-poke make (gx-ids '(2 0 5) '(3) dt) x codegen?))))
    (let ((r (run gather 's32 9 #t)))
      (test-assert "gather, mode error: the kernel runs" (memq 'segop/codegen-gather (caddr r)))
      (test-assert "gather, mode error: an index out of range is an error"
        (gx-mentions? (car r) "index out of range")))
    (test-assert "gather, mode error: a negative index is an error"
      (gx-mentions? (car (run gather 's64 -1 #t)) "index out of range"))
    (test-assert "gather: a non-integral float index is an error"
      (gx-mentions? (car (run gather 'f32 1.5 #t)) "not an integer"))
    (test-assert "gather: a NaN index is an error"
      (gx-mentions? (car (run gather 'f64 +nan.0 #t)) "not an integer"))
    (test-assert "gather: an infinite index is an error"
      (car (run gather 'f64 +inf.0 #t)))
    (let ((gen (run fill 's32 9 #t)) (host (run fill 's32 9 #f)))
      (test-assert "gather, mode fill: no error, values equal the host"
        (and (not (car gen)) (equal? (cadr gen) (cadr host)))))
    (let ((gen (run fill 'f32 1.0e30 #t)) (host (run fill 'f32 1.0e30 #f)))
      (test-assert "gather, mode fill: a huge integral float index reads the fill"
        (and (not (car gen)) (equal? (cadr gen) (cadr host)))))
    (let ((r (run rbi 's32 6 #t)))
      (test-assert "reduce-by-index, mode error: the kernel runs"
        (memq 'segop/codegen-reduce-by-index (caddr r)))
      (test-assert "reduce-by-index, mode error: an index out of range is an error"
        (gx-mentions? (car r) "index out of range")))
    (test-assert "reduce-by-index: a non-integral float index is an error"
      (gx-mentions? (car (run rbi 'f32 0.5 #t)) "not an integer"))
    (let ((gen (run skip 's32 6 #t)) (host (run skip 's32 6 #f)))
      (test-assert "reduce-by-index, mode skip: no error, values equal the host"
        (and (not (car gen)) (equal? (cadr gen) (cadr host)))))
    (let ((gen (run gather 's32 4 #t)) (host (run gather 's32 4 #f)))
      (test-assert "rebound indices in range give the host values"
        (and (not (car gen)) (equal? (cadr gen) (cadr host)))))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 4 - Fusion policies and gradients
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(test-group "fusion policies and gradients"
  (let* ((T    (gx-arr '(4 6) 'f32 1))
         (ids  (gx-ids (gx-idx-list 5 6 2) '(5) 's32))
         (outs (list (morph-exp (morph-gather T ids axis: 1))
                     (morph+ (morph-reduce-by-index 'max T ids (gx-arr '(4 5) 'f32 3) axis: 1) T)))
         (host (gx-replay outs #f)))
    (for-each
     (lambda (policy)
       (let ((gen (gx-replay outs #t policy: policy)))
         (test-assert (sprintf "fusion policy ~a: kernels run, values equal the host" policy)
           (and (memq 'segop/codegen-gather (list-ref gen 3))
                (memq 'segop/codegen-reduce-by-index (list-ref gen 3))
                (equal? (cadr gen) (cadr host)) (equal? (caddr gen) (cadr host))))))
     '(#f #t all)))
  ;; The gradient of a gather along axis 1 is a reduction by index along
  ;; axis 1, which the code generator takes.
  (let* ((T  (gx-arr '(3 6) 'f64 4))
         (C  (gx-arr '(3 5) 'f64 5))
         (ids (gx-ids '(4 0 2 2 1) '(5) 's32))
         (grads (lambda (codegen? policy)
                  (gx-with codegen?
                           (lambda ()
                             (let* ((v     (am:make-var T #t))
                                    (loss  (am:var-sum (am:var* (am:var-gather v ids axis: 1) (am:make-var C #f))))
                                    (fwd   (morphism-to-ssa loss))
                                    (joint (ssa-vjp fwd (list (ssa-constant-id fwd T)) (ssa-loss-binding-val fwd)))
                                    (ctx   (make-morphism-context))
                                    (run   (lambda ()
                                             (let ((res (ssa-realize/ctx ctx joint)))
                                               (unless (eq? (context-mode ctx) 'replay) (finalize-context! ctx))
                                               (reset-context! ctx)
                                               (map gx-elements res)))))
                               (run)
                               (list (run) (gx-tags joint))))
                           policy: policy)))
         (host (grads #f #t)))
    (for-each
     (lambda (policy)
       (let ((gen (grads #t policy)))
         (test-assert (sprintf "ssa-vjp, fusion policy ~a: gradients equal the host" policy)
           (and (memq 'segop/codegen-reduce-by-index (cadr gen))
                (equal? (car gen) (car host))))))
     '(#t all))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 5 - SSA functions with indices as arguments
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (gx-fn-build args)
  (let ((g (am:var-gather (cdr (assq 'T args)) (cdr (assq 'ids args)) axis: 1)))
    `((loss . ,(am:var-sum (am:var* g (cdr (assq 'C args))))) (g . ,g))))

(test-group "SSA functions with indices as arguments"
  (let* ((T  (gx-arr '(3 6) 'f64 1))
         (C  (gx-arr '(3 5) 'f64 2))
         (stats0 (cdr (assq 'kernels (crunch-codegen-stats))))
         (make (lambda (codegen?)
                 (gx-with codegen? (lambda () (make-ssa-function gx-fn-build wrt: '(T) scalar-output: 'loss)))))
         (gen  (make #t))
         (host (make #f))
         (call (lambda (f codegen? ids)
                 (gx-with codegen?
                          (lambda ()
                            (let-values (((o g) (ssa-function-call f `((T . ,T) (ids . ,ids) (C . ,C)))))
                              (list (gx-elements (cdr (assq 'g o))) (gx-elements (cdr (assq 'T g)))))))))
         (same (lambda (ilst dt)
                 (let ((ids (gx-ids ilst '(5) dt)))
                   (equal? (call gen #t ids) (call host #f ids))))))
    (test-assert "outputs and gradients follow the indices of each call"
      (and (same '(4 0 2 2 1) 's32) (same '(5 5 5 0 1) 's32) (same '(0 1 2 3 4) 's32)
           (same '(4 0 2 2 1) 's32)))
    (test "one specialization for s32 indices" 1 (length (ssa-function-specializations gen)))
    (test-assert "float indices get their own specialization"
      (and (same '(1 1 3 0 2) 'f32) (same '(2 4 0 0 5) 'f32)
           (= 2 (length (ssa-function-specializations gen)))))
    (test-assert "the kernels ran as compiled code"
      (> (cdr (assq 'kernels (crunch-codegen-stats))) stats0))))

(test-exit)
