# XPv4 D=128 on the 6-hop reasoner lifting

**Six-hop associative reasoning over 2^20 memories at D = 128** on the XPv4 page
hierarchy, with a brute-force FP32 oracle.

Each memory is a key `K_t` paired with a value `V_t`, both unit vectors in
R^128. A hidden chain `Node0 -> Node1 -> ... -> Node6` is planted (hop `h`:
`K = Node_h`, `V = Node_{h+1}`), the query starts as a corrupted cue of
`Node0`, and at each hop the engine takes the exact top-K by `<Q, K_t>`,
softmax-weights them (`beta`) and returns the weighted mean of `V_t` as the
next query (with a small re-injected noise).

XPv4 finds the same top-K set as the brute force with page/chunk pruning using
the exact dual bound

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

both provably `>= max_t <Q,K_t>`. The top-K ids are checked for set equality
against the exhaustive scan, and the chain is followed to see whether each hop's
mean is closest to the planted next node.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

`SIGMA=0.02 BETA=6 CUE=0.3 REINJ=0.05 DP=0.05 DC=0.02`:

```
Build+index: 31214.1 ms (D=128, N=1048576, hops=6, beta=6.0, sigma=0.02 cue=0.30)
Brute top-K softmax: 1690.1 ms | edges found 6/6
XPv4: 2498.2 ms | chunks 80427/393216 (20.454%) | bounds 0 viol (worst 0.000e+00)
RESULT: PASS
exit 0
```

- **Chain recovered 6/6**: every hop's mean is closest to the planted next node,
  and the XPv4 top-K set equals the brute-force set at every hop.
- **Pruning**: 80,427 chunk-openings over the 6 hops = 20.5% of 393,216.
- **0 bound violations** over all pages and chunks at every hop.
- **No speedup is claimed**: the XPv4 timer includes a naive O(pages^2) page
  sort and a `qsort` of the candidates, which a production radix/GPU version
  would replace. The pruning fraction is the meaningful metric here.

## Honest limits

- The bounds are exact FP32 real arithmetic (the XPv4 algebra, not the int8
  quantized production kernel).
- `DP`/`DC` are heuristic pruning margins; the stop rule is exact given a valid
  bound.
- The chain is planted as `K=Node_h, V=Node_{h+1}`, so the "reasoning" is
  nearest-neighbour retrieval of a planted node, not learned inference.
- Synthetic associative memory (page-clustered Gaussian background). The result
  depends on the noise levels: `sigma`, `cue`, `reinj`, `beta` are all tunable
  and the 6/6 is for the values above.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_reasoner_d128.c -o xp_reasoner_d128 -lm
./xp_reasoner_d128
BETA=8 SIGMA=0.02 ./xp_reasoner_d128
```

or `./run.sh` / `make run`.

## License

MIT.
