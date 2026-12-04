# Changelog

## Versioning

### v1.0.0rc1 (unreleased)

* `DistributedAttentionS2` takes `kv_exchange="ring"`: the keys and values travel around the spatial group one block per step, each hop overlapped with the attention to the block before, and the partial outputs are merged by their log-sum-exps, so a rank holds at most four blocks of keys and values (its own, the one it attends to, the one in flight and a copy of the received one) rather than the whole grid. Every block runs the fused kernel SDPA would choose, cuDNN first with the log-weight mask, through the ATen ops that return the log-sum-exp; the backward runs their backward per block with the merged output and log-sum-exp and carries float32 key and value gradients back to their owners around the ring. Results agree with `AttentionS2` up to the order of summation. Attention dropout and double backward are not supported with `"ring"`; `"all-gather"` stays the default. `AttentionS2` routes its SDPA call through a new `_attend` method, unchanged in behaviour.
* **Breaking** for models pickled whole: the attention modules are split into `attention.global_attention` and `attention.neighborhood_attention`, and `distributed.distributed_global_attention` and `distributed.distributed_neighborhood_attention`. `attention.attention` and `distributed.distributed_attention` keep re-exporting the layers, so imports are unchanged, but a model saved with `torch.save(model)` before the split refers to the old locations of private helpers and does not load; checkpoints of its `state_dict` load as before.
* New `DistributedAttentionS2`, the distributed counterpart of the global `AttentionS2`. The projections run on every rank's own points; the keys and values are then all-gathered over the spatial group (`kv_exchange="all-gather"`, so far the only exchange), stacked into one collective, and every rank attends with its own queries to all of them in one call of `scaled_dot_product_attention`, with the fused kernels, cuDNN for the log-weight mask, dropout and autocast as in the serial layer; the backward reduce-scatters the key and value gradients. The mask is assembled once in the order the gathered keys arrive. Regular grids split along both axes, HEALPix along latitude, either side or both, product grids too; results agree with `AttentionS2` up to the order of summation. New primitives `gather_from_copy_to_spatial_region` and `reduce_from_scatter_to_spatial_region`, the spatial-group counterparts of the polar and azimuth ones, for chunks of any sizes.
* `DistributedNeighborhoodAttentionS2` takes `kv_exchange`, `"ring"` (the default, unchanged) or `"all-gather"`, on a pair of regular grids. With `"all-gather"` the keys and values are gathered over the azimuth group and attended to in one step, with an all-gather each for K and V (a reduce-scatter each for dK and dV in the backward) and one kernel launch per pass instead of chains of ring hops, at the cost of holding the full-width K/V band and, in the backward, full-width float32 gradients; the distributed guide compares the two. Both run the same kernels and agree up to the order of summation. `"all-gather"` is refused on HEALPix, which is not split along longitude. New primitive `gather_from_copy_to_azimuth_region`, an all-gather whose backward is a reduce-scatter. Its backward, used before only inside `reduce_from_scatter_to_azimuth_region`, now returns chunks of the sizes the forward gathered, where it reduce-scattered by the natural split and hung for any other; `reduce_from_scatter_to_azimuth_region` takes optional `shapes_` like its polar counterpart.
* New distributed primitives for ring exchanges: `ring_shift` moves a set of tensors one hop around the ring of a process group in one batched point-to-point exchange (optionally asynchronous, returning a `RingHandle`), and `ring_chunks` walks every rank's chunks around the ring, overlapping each hop with the caller's work. Chunks may differ in shape along any axis, as the (lat, lon) blocks over `spatial_group()` do, and `None` slots are carried along without being sent. `DistributedNeighborhoodAttentionS2` uses them for its azimuth ring, unchanged in behaviour; they are the transport for a distributed global attention.
* New distributed primitives `reduce_from_spatial_region` and `copy_to_spatial_region`, the counterparts of the polar and azimuth ones over the whole polar x azimuth block (`spatial_group()`): one all-reduce where chaining the two per-axis primitives takes two. `DistributedQuadratureS2` and `DistributedQuadratureVolume` reduce with one collective instead of two, and the bias integral of `DistributedSpectralConvS2` sums its gradient with one instead of two. Results agree with the chained reductions up to the order of summation.
* `torch_harmonics.distributed` has a spatial process group spanning the polar x azimuth block, `spatial_group()`, with `is_distributed_spatial`, `spatial_group_size`, `spatial_group_rank` and `spatial_rank_grid`, which maps each (polar, azimuth) chunk to its rank in the group. `init` creates it where both axes are split, uses the polar or azimuth group where only one is (as on HEALPix), and takes an existing one as `spatial_process_group`. **Behaviour change**: `init` now communicates. It is a collective over the default group, as `dist.new_group` is, so it has to be called on every rank of the default group, including other replicas of the decomposition, and with NCCL after `torch.cuda.set_device`; with NCCL bound to a device a new group is split off the default communicator, which every rank of that has to join. `finalize` destroys the spatial group it created or was given, unless it is the polar or azimuth group, and never destroys the default group (`dist.group.WORLD`), whichever group it was passed as; it resets its state even if destroying a group fails.
* `AttentionS2` asks SDPA for cuDNN's fused attention first when it applies the log-weight mask, i.e. on grids that are not equal-area. SDPA's default dispatch tries cuDNN only after the memory-efficient kernel, and FlashAttention takes no mask, so masked calls ran the memory-efficient kernel. On GB10 the layer's forward and backward under bf16 autocast are 1.5-1.6x faster; results agree with the memory-efficient kernel to the autocast tolerance. Where cuDNN cannot run (float32, dropout in training, large head dims) SDPA falls back to the memory-efficient kernel as before. The layer only reorders the backends enabled at the call and never enables one a caller disabled with `sdpa_kernel`; it needs `sdpa_kernel(..., set_priority=True)` and leaves the dispatch alone without it. The `log_point_weights` buffer is now `(1, 1, 1, npoints)`.
* `AttentionS2` shifts the log quadrature weights it uses as the softmax mask so that the largest is 0. Under autocast the mask is cast to fp16/bf16 with the query, and unshifted, at around -8 to -9 on a 1-degree grid, that rounding perturbed the quadrature weights by about 2 ULPs of the autocast dtype (up to 3% per point in bf16); shifted, by 0.06 ULPs. The shift cancels in the softmax, so float32 and float64 results change only by rounding.
* Fixed the example `W11LossS2` and `NormalLossS2` to differentiate in colatitude on the actual grid nodes. `NormalLossS2` includes the documented L1 term and applies each sample's mask to its own loss.
* The example `L2LossS2` now has a zero gradient at an exact fit. `DiceLossS2` skips fully ignored samples and gives zero loss and gradients for a fully ignored batch.
* **Breaking** for the example Ginzburg–Landau solver. The state now holds separate spectra for the real and imaginary fields, and the cubic term is `|u|²u`. Initialize the state with `SphereSolver.grid2spec` on a complex field or `SphereSolver.randspec(complex_field=True)`.
* Fixed the example FFT2 wrappers to retain the requested modes at `lmax=1` and restore negative latitude frequencies to their original bins after truncation.
* Fixed longitude Nyquist normalization in the regular-grid scalar and vector SHTs, including the distributed variants. When an even grid's Nyquist order is explicitly retained, analysis halves its FFT bin and synthesis combines the two signed harmonic contributions. A mode synthesized on a coarse grid now agrees with the same mode evaluated at shared longitudes on a finer grid.
* Experimental: a Hankel/Toeplitz tensor-core forward of the DISCO convolution for B200 / GB200 and H100, fp16 and bf16, allowed with `TORCH_HARMONICS_DISCO_ENABLE_HANKEL_KERNEL=1` (default off). `regular-kpacked` and `regular-fft` take it for the sizes it covers and run the kpacked forward elsewhere; it takes per-call scratch of about twice the input. The forward of the production layers is 15-25x faster than the kpacked forward on GB200 and 3.8-6.8x on H100, with the same accuracy. The H100 kernel is a wgmma port of the B200 one, and the two share their planning, input extension and host code.
* Restored forward-mode autodiff through `torch_harmonics.fft.rfft` and serial scalar and vector SHT analysis. Inputs carrying a tangent use the native FFT operations.
* `torch_harmonics.fft.rfft` has a backward that keeps only the length of its input, and `irfft` no longer synchronizes with the host. The backward of `torch.fft.rfft` saves the whole input and returns a stride-2 view of a full-length complex inverse, and the backward of the truncation to `nmodes` zero-filled and copied the full spectrum; the gradient is now one half-size `irfft` of the truncated gradient, contiguous, with nothing saved. `irfft` built its DC/Nyquist mask from Python, a host-to-device copy and stream synchronization per call; it is now built on the device. The SHTs, their distributed counterparts and `RingFFT` use both. On GB10 an SHT/ISHT round trip of 4x64x361x720 in float32 peaks about 200 MiB lower, and its forward and backward take 80 instead of 87 ms eager and 75 instead of 100 ms compiled. Results agree with before up to rounding; `torch.compile` and autocast behave as before. `rfft` and `irfft` now reject keywords other than `norm` with a `TypeError`.
* The distributed SHTs take `polar_exchange`, `"reduce-scatter"` (the default, unchanged) or `"transpose"`. With `"transpose"` the Legendre contraction is completed by two polar all-to-alls over the leading axis, as up to v0.8, instead of a reduce-scatter: each rank exchanges about `(nlat + lmax) * mmax_local * N / p` values instead of `lmax * mmax_local * N` in the forward and `nlat * mmax_local * N` in the inverse, which do not shrink with the polar group size `p`, but holds the Legendre tables of its orders for every latitude (analysis) or degree (synthesis), `p` times as much as now. The block layout of the tables and the output layout are the same either way. On 4 gloo ranks, a float64 T170 forward and inverse with 240 channels takes 0.55 s instead of 1.8 s (gh #393). The distributed guide describes when to choose which.
* **Breaking**: the example models `SphericalFourierNeuralOperator` and `LocalSphericalNeuralOperator` use the library's `SpectralConvS2` instead of a copy in `torch_harmonics.examples.models._layers`, which is removed together with its unused `operator_type` options. The blocks take grids and the spectral truncation instead of prebuilt transforms, and the models no longer hold `trans`, `itrans`, `trans_down` and `itrans_up`; each convolution builds its own transforms, whose tables are shared. The truncation, the gain of the initialization (apart from the library's factor of sqrt(2) on degree 0) and the skip connections are unchanged: with the spectral weights carried over, outputs agree with the old models to rounding. Checkpoints of these models do not load, since the spectral weights are now `(groups, in, out, lmax)` instead of `(out, in, lmax)`; `bias=True` now learns the library's spectral bias instead of a constant per channel, and a freshly initialized model draws different weights, so results of the examples and the training notebook change and are reproduced by retraining.
* **Breaking**: `DistributedDiscreteContinuousConvTransposeS2` takes a `polar_mode`, as `DistributedDiscreteContinuousConvS2` does, and on the latitude-longitude grids no longer all-gathers the per-basis-function intermediate over the polar ranks. With `polar_mode="halo-exchange"` (the default) each rank borrows the input latitudes that scatter onto its own output latitudes from its polar neighbours, before the weight contraction, so the exchange moves `in_channels` rather than `out_channels * K` values per point and the intermediate shrinks with the polar group instead of spanning every input latitude; the backward's reduce-scatter of that intermediate is gone too. With `polar_mode="reduce-scatter"` each rank scatters its own input latitudes onto every output latitude and the K-less output is reduce-scattered, which serves any cutoff. A cutoff whose support reaches past the neighbouring polar ranks now raises a `ValueError` at construction under the default, naming `"reduce-scatter"`; it used to work through the all-gather. HEALPix layers gain the same `"reduce-scatter"` fallback. `DistributedDiscreteContinuousConvS2` on the latitude-longitude grids plans its halo the same way, from the input latitudes psi actually reaches, instead of a symmetric radius from the cutoff with zero rows beyond the poles: halos can be narrower and one-sided, and a polar decomposition the geometric bound refused may now be accepted. Both layers, on both kinds of grid, share one setup. `DistributedDiscreteContinuousConvS2.r_lat` is gone.
* The weight contractions of the DISCO convolutions, forward and transpose, serial and distributed, regular and ragged, are batched matmuls over the groups instead of `einsum`. `einsum` made the spatial axes the GEMM's rows and copied the K-expanded tensor in and out of that layout. With batch size 1, the transpose layer's input gradient is 1.3-5x faster on H100 and GB200 (a 780 -> 65 channel layer at 721x1440 in float16 drops from 21 to 4 ms on GB200), and the grouped forward output 1.5-2.4x; with batch size 4 the contractions are 2-28x faster. The ungrouped float32 weight gradient at batch size 4 is up to 1.7x slower; everything else is within a few percent. Results agree with `einsum` up to rounding.
* `DiscreteContinuousConvS2(fused=True)` recomputes the K-expanded intermediate in backward with the contraction its forward ran: the tensor-core kpacked kernel for float16 and bfloat16 where it is available, instead of always the arc gather. On GB200 the arc gather took 1.2-2x as long as a kpacked forward (about 460 ms against 231 ms for a 780 -> 65 channel layer at 721x1440 in float16); the recompute now costs one forward of the kernel the layer uses. The recomputed intermediate is now bitwise the one an unfused layer saves, so the fused and unfused weight gradients agree exactly.
* Documented that `torch.compile` of the float32 vector SHTs can give wrong results on PyTorch before 2.13: on H100 with PyTorch 2.12 (NGC 26.04) inductor's compiled `InverseRealVectorSHT` was wrong by up to 1e7 ULPs and nondeterministic, and only disabling inductor padding avoided it. PyTorch 2.13 (NGC 26.06) is exact on the same GPU; eager mode is unaffected. The vector `test_compile` is skipped on CUDA with PyTorch before 2.13.
* The SHTs store their Legendre tables in blocks of orders, each holding only the degrees its orders have (`l >= m`, and `l - m < lmmax` when set). That roughly halves the tables and the Legendre contraction of a triangular truncation: at 721x1440 with `lmax = mmax = 720`, each table shrinks from 1.4 to 0.73 GiB in float32. The new keyword `block_size` sets the orders per block, `None` keeps one dense table; the default is `$TORCH_HARMONICS_SHT_BLOCK_SIZE` if set (an integer, or `none`), else 32. Transforms share tables only with transforms of the same block size. `weights`, `pct` and `dpct` are now read-only properties that assemble the dense table on access; the buffers are `weights_0`, `weights_1`, ... (`pct_i`, `dpct_i`).
* Identical layers share their precomputed tables instead of each holding a copy: SHT Legendre tables and projection weights (serial and distributed), DISCO and neighborhood-attention backend state, and the point weights of `AttentionS2`. One copy is kept per configuration, device and dtype; `.to()`, `.half()` and friends, and deep copies, switch to the shared copy. Tables are held weakly by a process-wide registry (`torch_harmonics.cache.shared_table`), so deleting a model frees them, where the old `lru_cache` kept up to 20 per builder alive. Precision-reduced copies are never handed to layers converted directly, and `to_empty()` off the meta device restores the tables. Eight identical SHT pairs on a 181x360 grid take 24 MB of GPU memory instead of 192 MB.
* **Behaviour change**: shared tables are read-only. They are non-persistent buffers, never in a checkpoint, but writing into one in place now changes it for every layer sharing it. `_precompute_legpoly`, `_precompute_dlegpoly`, `_precompute_folded_projection` and the DISCO psi precomputes return the shared table rather than a copy and no longer expose `cache_info`/`cache_clear`.
* **Breaking**: SHT bounds remain independent; an `mmax`-only call sets `lmax = mmax`, while an `lmax`-only call sets `mmax = lmax` and requires explicit `mmax` above the recoverable order. The no-argument default remains triangular, and `truncate_sht()` returns `SpectralGrid` instead of a tuple. `SpectralGrid` carries a `onesided` flag, `True` for the `m >= 0` storage of the real SHTs; two-sided grids are reserved for complex SHTs and rejected for now.
* **Breaking**: The SHTs and their distributed counterparts take an optional `lmmax` after `mmax`, retaining only modes with `l - m < lmmax`. `norm` and `csphase` are now keyword-only, so the signature reads `(grid, lmax, mmax, lmmax, *, norm, csphase)`.
* SHT transforms support independent non-inclusive `lmax`, `mmax`, and optional `lmmax` bounds for trapezoidal, rhomboidal, and pentagonal spectral truncation. `SpectralConvS2` and `DistributedSpectralConvS2` retain their square spectral dimensions and weight layouts.
* `DistributedSpectralConvS2` takes `polar_exchange`, as the distributed SHTs do, and passes it to both of its transforms. The printed layer of `SpectralConvS2` and `DistributedSpectralConvS2` includes `bias`, and the distributed one includes `polar_exchange`.
* `SpectralConvS2` and `DistributedSpectralConvS2` accept `operator_type`. `"complex-degree"` remains the default and accepts existing checkpoints. `"driscoll-healy"` uses real degree-wise weights for an isotropic convolution when degrees are complete and spectral bias is disabled. `"diagonal"` learns complex weights for each degree and order, with real weights at order zero. Under autocast, the real channel contraction can run in FP16 or BF16 while both SHTs compute in at least FP32.
* New public, immutable `SpectralGrid` describes SHT coefficient support; forward and inverse transforms expose their input and output domains through `grid_in` and `grid_out`.
* Added `Fejer1Grid` (`"fejer1"`), a pole-excluding regular grid with FFT-based Fejér quadrature. Its native direct-analysis bound is `lmax = (nlat + 1) // 2`; inverse transforms evaluate harmonics on the Fejér-1 nodes.
* Scalar and vector SHT analysis, serial and distributed, uses precomputed folded Clenshaw-Curtis projection weights on equiangular and Fejér-1 grids when explicit `lmax` exceeds `grid.max_exact_degree`. This is the latitude resampling of DUCC and Reinecke, Belkner and Carron (2023), folded into the weights at construction. Band-limited recovery requires `lmax <= nlat - 1` for equiangular or `lmax <= nlat` for Fejér-1, and `mmax <= (nlon + 1) // 2` for both. The longitude bound excludes the even-`nlon` Nyquist order. Larger dimensions retain direct quadrature without clamping; accepted dimensions do not imply accurate recovery. Half-grid interpolation suppresses the unpaired Nyquist cosine to preserve zero-order reality.
* `RegularGridS2` exposes forward recovery bounds; oversized Gauss and Lobatto analysis raises, while equiangular and Fejér-1 analysis warns.
* **Breaking**: The SHT order bound `max_azimuthal_order` is `(nlon + 1) // 2` instead of `nlon // 2 + 1`. For even `nlon` the Nyquist order `nlon / 2` is no longer retained by default: its sine component vanishes at every longitude node, so its complex coefficient cannot be recovered. Defaults change only where longitude sampling binds, e.g. a 64x64 Gauss grid now truncates to (32, 32) instead of (33, 33); grids with `nlon = 2 * nlat` are unaffected.
* **Breaking**: `GaussianRandomFieldS2` samples are now isotropic. Orders `m > 0` carried twice the power of `m = 0`, so the variance depended on latitude (at the pole it was 0.52-0.63 of its equatorial value on the grids tested). Orders `m > 0` of `sqrt_eig` are scaled by `1 / sqrt(2)`; samples for a given seed or `xi` change and the variance at the equator roughly halves. `sqrt_eig` is a persistent buffer, so a checkpoint from before this change restores the old scaling. The overall scale, `sum_l C_l (2l + 1) / (4 pi)^2`, is unchanged.
* Fixed FP16 overflow during bilinear pole expansion in `DistributedResampleS2`. The local and global ring sums use at least float32 until division by the global longitude count, so a representable pole mean stays finite even when its ring sum exceeds the FP16 range.
* Fixed `bilinear-spherical` mode in `ResampleS2` and `DistributedResampleS2` rounding small angular differences to zero. Shortest-arc interpolation now reduces whole turns without adding pi to the difference.
* Fixed `ResampleS2` and `DistributedResampleS2` rounding their interpolation weights to float32, which limited float64 data to an error of about 1e-9 with or without `.double()`. The weights are kept in float64 and cast to the dtype of the input at use, as in the SHTs and `QuadratureS2`; float32 results are unchanged, and a move to a device without float64 downcasts them like the other layers.
* Fixed regular-grid DISCO setup with empty filter support and removed a reference-backend check that rejected grids with fewer input longitudes than output latitudes.
* Fixed `DiscreteContinuousConvS2` and `DiscreteContinuousConvTransposeS2` failing on MPS: the torch reference backends built their sparse psi in float64 and moved it to the device, which MPS rejects (`Cannot convert a MPS Tensor to float64 dtype`). The reference psi is now built in the dtype of the layer, float64 for a float64 layer and float32 otherwise, as the attention references build their weights; `DiscreteContinuousConv` has a `dtype` property, so `.double()` and `.float()` prepare the backend again. These layers and the example models built on them (`LocalSphericalNeuralOperator`, ...) now run on MPS. A float64 input through a float32 layer on the reference path now contracts with a float32 psi instead of a float64 one; the weights of the layer are float32, so the attainable accuracy of the output does not change.
* Fixed DISCO's `geometric` basis normalization (including the legacy `area ratio` alias) to divide by the spherical cap's area fraction. This halves the convolution term for existing weights when the previous denominator was above the minimum normalization scale.
* Fixed GaussianRandomFieldS2 computing its spectrum in the global default dtype instead of dtype, which lost float64 precision and zeroed spectra for large tau.
* Fixed `RealVectorSHT` and `DistributedRealVectorSHT` computing the `1/(l(l+1))` degree factor of their analysis weights in float32, which limited float64 vector analysis to a relative accuracy of about 1e-7.
* Fixed `SpectralConvS2` and `DistributedSpectralConvS2` downcasting float64 inputs to float32 and the distributed layer failing on float64 inputs with spectral bias. Both layers now preserve float64 precision throughout the forward pass.
* Fixed double backward (`create_graph=True`) through the distributed layers, which dropped the second-order terms that pass through communication, silently or with an error. The backward of every communication primitive now calls the primitive's adjoint, so gradient penalties and Hessian-vector products through the distributed DISCO convolutions and SHTs match the serial layers; first-order gradients are unchanged. The ring backend of `DistributedNeighborhoodAttentionS2` raises under `create_graph=True` instead.
* Fixed double backward (`create_graph=True`) through `NeighborhoodAttentionS2`, which returned zero second-order gradients with the optimized kernels and raised with the regular torch reference.
* `polar_halo_exchange` and `polar_halo_reduce` take a `lat_dim` argument, so channels-last tensors can be exchanged directly.
* `polar_halo_exchange` and `polar_halo_reduce` are the identity for a halo radius of 0 and post no point-to-point messages, and `DistributedDiscreteContinuousConvS2` skips the exchange then, as `DistributedNeighborhoodAttentionS2` already did. Up to v0.9.3 a zero-width exchange sent the whole band against a zero-row receive (fixed in v0.9.4).
* Fixed `ZernikeFilterBasis` computing its factorials in float32, which made the radial polynomials wrong beyond the first few degrees (`R_n^m(1)` was 1.07 at n = 16 and 4.0 at n = 20). Filters with a large `kernel_shape` change.
* Fixed high-order `ZernikeFilterBasis` filters losing accuracy through cancellation or raising `OverflowError` during setup. The radial polynomials now use a Jacobi recurrence.
* `ZernikeFilterBasis` evaluates its radial polynomials once per distinct `(n, m)` pair instead of once per point, and the radial part once per basis function instead of once per branch. The setup of a DISCO convolution with `basis_type="zernike"` is about 2x faster at `kernel_shape` 5 and 5x at 9; the filters are unchanged up to rounding.
* **Breaking**: layers take a grid descriptor instead of a resolution and a grid name, e.g. `RealSHT(as_grid("legendre-gauss", nlat=n, nlon=2*n))`, and `grid_in`/`grid_out` when mapping between grids; the old arguments raise a `TypeError`.
* **Breaking**: renamed or moved since v0.9.3: `lats_in`/`lats_out` are now `colats_in`/`colats_out` (`ResampleS2`, `DistributedResampleS2`, `latitude_support_band`, `compute_polar_halo_radius`); `QuadratureS2` moved from `torch_harmonics.quadrature` to `torch_harmonics.integration`; `NeighborhoodAttentionS2.quad_weights` became the backend buffer `ring_weights`; `AttentionS2.log_quad_weights` is now `log_point_weights`; the shallow-water example's `quad_weights` buffer is per-point and no longer checkpointed.
* **Breaking**: removed `torch_harmonics.legendre.clm`, which nothing in the library used. Its factorial ratio underflows to zero from degree ~120 on; `legpoly` builds the normalization into its recursion instead.
* New `as_grid` builds a grid descriptor from a grid type and its parameters by keyword, e.g. `as_grid("equiangular", nlat=128, nlon=256)`, validated against the type; `grid_params` lists what a type takes.
* `as_grid(descriptor, **params)` accepts only the descriptor type's own parameters and raises on anything else.
* Grid descriptors form a hierarchy of `PointSetS2` (points and weights), `GridS2` (isolatitude rings) and `RegularGridS2` (rings of equal length), with matching `GridShardS2`/`RegularGridShardS2`.
* New `require_point_set`, `require_grid` and `require_regular_grid` guards state which of these levels each routine needs, so an unsupported grid fails at construction.
* Added standardized input shape checks to every layer, with tests verifying each layer's shape contract.
* Tests: TF32 is switched off once for the whole session in `tests/conftest.py` instead of per test class. The test files no longer have a `unittest.main()` entry point, which bypassed conftest.py; run them with pytest, e.g. `python -m pytest tests/test_sht.py`. NVIDIA's PyTorch containers enable TF32 by default (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`), and the setting is process-global, so a class that did not opt out ran with or without it depending on test order; the CUDA resample and Poisson tests, which compare against float32 einsum references, failed whenever they ran before any class that did.
* **Behaviour change**: `QuadratureS2` and `DistributedQuadratureS2` keep their `quad_weight` buffer in float64 and cast it at use, as the SHTs do with their Legendre weights. float64 fields now integrate with float64 weights instead of float32 ones; float32 and lower-precision inputs give the same results as before. Moved to a device without float64 (MPS), these layers and the SHTs downcast their float64 weights to float32 rather than failing.
* New radial grids `GeometricRadialGrid` and `LegendreGaussRadialGrid` (also `as_radial_grid`), and `SphericalProductGrid(angular, radial)` for volumetric fields `(..., nr, *angular.shape)` on balls, shells and exterior domains. Every layer accepts a product grid and acts on each shell alike, with the radius as a batch axis; `QuadratureVolume` and `DistributedQuadratureVolume` integrate over the volume.
* New radial Poisson solver example, `RadialPoissonSolver` and `RadialPoissonDataset` in `torch_harmonics.examples`, solving `lap u = f` on `(0, inf) x S2` and `[R, inf) x S2` subject to `u -> 0` at infinity, with `u = 0` on the inner sphere of the exterior domain. Both take a `SphericalProductGrid` whose radial grid sets the domain, e.g. a `GeometricRadialGrid` spanning several decades in radius. It combines an exact per-degree Green's operator in the radial direction with a spherical harmonic transform in the angular directions. The solver keeps its buffers in float64 and casts them at use, so it solves in the precision of the source, and the source generators take a `dtype`. `RadialPoissonDataset` solves in float32, like `ShallowWaterDataset`. New tutorial notebook: `notebooks/poisson_equation.ipynb`.
* New `HealpixGrid(nside)` (also `as_grid("healpix", nside=...)`), the HEALPix pixelization in RING order. Every layer accepts it, serial and distributed, with flat `(..., npix)` fields; the distributed layers decompose it along latitude only, see `HealpixGridShardS2`. The entries below describe what is specific to each layer.
* `RealSHT`, `InverseRealSHT`, `RealVectorSHT` and `InverseRealVectorSHT` accept a `HealpixGrid`: flat `(..., npix)` fields (`(..., 2, npix)` for vector fields), the usual `(..., lmax, mmax)` coefficients, default `lmax = mmax = 2 * nside` and up to `3 * nside`. Each ring is Fourier transformed at its own length and phase, with orders beyond its Nyquist limit aliased rather than dropped. Synthesis is exact. Analysis uses ring weights computed at construction (`healpix_ring_weights`, exact for zonal harmonics below `3 * nside`) and is approximate, about 1e-2 relative error at the default band. The vector coefficients relate to healpy's spin-1 ones by `a_E = sqrt(l(l+1)) s`, `a_B = -sqrt(l(l+1)) t`. Their Legendre tables and ring-FFT index tables are shared between identical transforms, like those of the regular grids. The distributed SHTs accept HEALPix as well, see below.
* `RealSHT` and `RealVectorSHT` take `iter=k` (default 0), Jacobi iterations `a <- a + A(f - S a)` that refine the analysis on grids without an exact quadrature. On HEALPix `iter=3` reaches about 1e-6, as healpy's `map2alm(..., iter=3)`.
* New `PointSetS2.default_sht_degree`, the default `lmax` of `truncate_sht`: `max_exact_degree` on every grid that has one, `2 * nside` on HEALPix, which also declares `max_recoverable_degree` and `max_azimuthal_order`.
* New `HealpixGrid.from_level(level)` builds the grid at refinement level `level`, i.e. `nside = 2**level`.
* `GaussianRandomFieldS2` accepts a `HealpixGrid` and returns flat `(N, npix)` samples, with the same isotropy as on a regular grid. The `nlat` and `nlon` attributes are removed; use `grid.shape`.
* `ResampleS2` accepts a `HealpixGrid` as `grid_in`, `grid_out` or both, with flat `(..., npix)` fields on a HEALPix side. Without a dense `(nlat, nlon)` layout, each output point is interpolated from four input points: the two that bracket its longitude on each of the two rings that bracket its colatitude, at that ring's own length and phase, with the poles filled from the adjacent ring as before. Pairs of regular grids keep the separable path and their results. In the spherical mode a pair involving HEALPix interpolates along longitude first, so it differs from the regular path where an arc wraps. `DistributedResampleS2` accepts HEALPix as well, see below.
* `SpectralConvS2` accepts a `HealpixGrid` as `grid_in`, `grid_out` or both, so it maps between HEALPix and regular grids as well as within either: fields are flat `(batch, channels, npix)` on a HEALPix side. The weights keep their `(num_groups, in, out, lmax)` layout and the layer stays isotropic, so it commutes with a quarter turn about the polar axis, which is a symmetry of the HEALPix grid. HEALPix analysis is approximate (see `RealSHT`), so the layer inherits that error on a HEALPix input. `DistributedSpectralConvS2` accepts HEALPix as well, see below.
* New `HealpixGridShardS2`, the piece of a `HealpixGrid` one rank holds under a latitude decomposition: `grid.shard(polar=(rank, size))` cuts the rings into contiguous bands of about equal pixel count, so a local field is a slice of the flat `(..., npix)` axis. There is no azimuthal split, so `shard(azimuth=(r, size))` raises for `size > 1`. `DistributedQuadratureS2` and `DistributedQuadratureVolume` accept a `HealpixGrid`.
* `DistributedRealSHT`, `DistributedInverseRealSHT`, `DistributedRealVectorSHT` and `DistributedInverseRealVectorSHT` accept a `HealpixGrid`. Each polar rank holds its band of rings of the flat `(..., npix)` field and Fourier transforms them locally; the Legendre contraction and its reduce-scatter are those of the regular grids, so the coefficients are split as there, degrees across the polar group, and no transpose is needed. There is no azimuth split, so an azimuth group of more than one rank raises. `DistributedRealSHT` and `DistributedRealVectorSHT` take `iter`, as the serial transforms do. `RingFFT` takes `rings=(rmin, rmax)` to transform a contiguous band of rings.
* `reduce_from_scatter_to_polar_region` takes optional per-rank `shapes_`, for splits other than the natural one. Fixed the backward of `gather_from_copy_to_polar_region`, whose reduce-scatter assumed the natural split and so was wrong for any other `shapes_`.
* `DistributedSpectralConvS2` accepts a `HealpixGrid` as `grid_in`, `grid_out` or both, on an azimuth group of one rank: the local field is the rank's band of rings of the flat `(..., npix)` axis, and the spectral layout is that of the regular grids, so the weights stay split along `l` across the polar group and HEALPix and regular grids mix on the two sides. An azimuth group of more than one rank raises `NotImplementedError`. Its `nlat_in`, `nlon_in`, `nlat_out` and `nlon_out` attributes are removed, as on `SpectralConvS2`; use `grid_in.shape` and `grid_out.shape`.
* `DistributedNeighborhoodAttentionS2` accepts a `HealpixGrid` as `grid_in`, `grid_out` or both, on an azimuth group of one rank, with fields `(batch, channels, npix_local)` on a HEALPix side. Each rank borrows the whole input rings its output points reach from its polar neighbours, through a `PolarHaloPlan.from_needs` plan, and runs the serial ragged backends on that band: `ragged-halo-optimized` (CPU and CUDA) and `ragged-halo-reference`, so unlike a pair of regular grids a ragged layer takes `optimized_kernel=False` and float64. The results match the serial layer. An azimuth group of more than one rank raises `NotImplementedError`, and a `theta_cutoff` reaching past the neighbouring bands a `ValueError`.
* `DistributedDiscreteContinuousConvS2` and `DistributedDiscreteContinuousConvTransposeS2` accept a `HealpixGrid` as `grid_in`, `grid_out` or both, on an azimuth group of one rank, with fields `(batch, channels, npix_local)` on a HEALPix side. Each rank runs the serial ragged backends on its block of the serial psi. The forward convolution with `polar_mode="halo-exchange"` keeps the rows of its own output points and borrows the whole input rings they reach through a `PolarHaloPlan.from_needs` plan; with `polar_mode="reduce-scatter"` it keeps the columns of its own input points and reduce-scatters the output. The transpose convolution keeps the columns of its own output points and borrows the input rings that scatter onto them, before the weight contraction. The results match the serial layers. An azimuth group of more than one rank raises `NotImplementedError`, and a `theta_cutoff` reaching past the neighbouring bands a `ValueError`. `DistributedDiscreteContinuousConvS2` no longer sets the unused `nlat_in_local`, `nlon_in_local` and `nlon_out_local`; `shard_in.shape` and `shard_out.shape` carry this rank's extents.
* `DistributedResampleS2` accepts a `HealpixGrid` as `grid_in`, `grid_out` or both, on an azimuth group of one rank, with the local field the rank's band of the flat `(..., npix)` axis. Such a pair is interpolated point by point, as in `ResampleS2`: one polar transpose makes the whole input field local with the channels split, the serial interpolation runs on it, and a second transpose cuts the output into the polar bands. The results match the serial layer's. An azimuth group of more than one rank raises `NotImplementedError`. Pairs of regular grids keep the separable path.
* `DistributedResampleS2` flattens all leading dimensions into the axis its transposes split and zero-pads it when it is shorter than the process group, as the distributed SHTs do. Fewer channels than ranks no longer raise, and the batch counts towards the split.
* `distributed_transpose_polar` and `distributed_transpose_azimuth` take optional per-rank `split_shapes_` for the dimension they scatter, for splits other than the natural one. Fixed their backward, which scattered the gradient back in the natural split instead of the chunks the input came in, and so was wrong for any other `shapes_`.
* **Breaking**: `polar_halo_exchange(x, halo, lat_dim)` and `polar_halo_reduce(y, halo, lat_dim)` take a `PolarHaloPlan` instead of a radius: a static per-rank plan of how many entries a rank receives from and sends to each polar neighbour, which may differ per side and per rank, and how many zeros it pads where there is none. `PolarHaloPlan.symmetric(r_lat, rank, size)` is the old radius, `r_lat` rows on each side zero-padded at the poles; `PolarHaloPlan.from_needs(shapes, needs, rank)` builds a plan from the range every rank reads, which may be uneven, as on the bands of rings of a HEALPix grid, and raises on every rank alike if a range reaches past an immediate neighbour. A radius, by position or as `r_lat=`, raises a `TypeError` naming `PolarHaloPlan.symmetric`. `polar_halo_reduce` no longer takes `nlat_local`, which follows from the plan. The distributed attention and DISCO layers hold their plan as `halo`. A side with nothing to move posts no message; so that a rank with nothing to move at all cannot hang NCCL's first exchange on the group, the polar group runs one collective every member joins before its first halo exchange.
* The README and the grids, distributed and layer docs list the layers that accept HEALPix and its latitude-only decomposition. The distributed guide's description of the SHT's communication now matches the reduce-scatter scheme.
* New `PointSetS2.is_equal_area`, `True` for HEALPix and `False` for every latitude-longitude grid.
* New `PointSetS2.coords` gives every point's `(colat, lon)` in the order a field is stored in.
* New `GridS2.ring_weights(dtype)` and `GridS2.point_weights(dtype)` give the quadrature weights per ring and per point, computed in the requested dtype.
* `plot_sphere` takes a `grid` argument that places the samples at the grid's actual latitudes, and draws ragged grids such as HEALPix by nearest-point resampling.
* The example losses' `get_quadrature_weights(tile=False)` raises on grids that are not regular.
* `NeighborhoodAttentionS2` accepts any `GridS2` on either side, including HEALPix and mixed pairs, with new compiled CPU and CUDA kernels for ragged grids.
* `AttentionS2` accepts any `GridS2` on either side, no longer requires `nlon_in` to be a multiple of `nlon_out`, and projects channels-last like `NeighborhoodAttentionS2`.
* **Breaking**: `AttentionS2` and `NeighborhoodAttentionS2` have a key bias (`k_bias`) only with `use_qknorm=True`. Without qk-norm it shifts all scores of a query equally, which the softmax removes, so it never changed the output and its gradient was always zero. Old checkpoints still load with `strict=True` and give the same results, but optimizer states saved with the old parameter list no longer match.
* The `scale` of `AttentionS2` and `NeighborhoodAttentionS2` is validated: a number or a 0-dimensional tensor, either holding a positive finite value; a tensor is trained when it is an `nn.Parameter`. Both layers store the default `1/sqrt(channels per head)` as a float, where `AttentionS2` used to keep `None`.
* **Breaking**: `AttentionS2`, `NeighborhoodAttentionS2` and `DistributedNeighborhoodAttentionS2` require key and value to have the query's batch size. A key/value batch of one used to be broadcast by `AttentionS2` and by the torch reference of `NeighborhoodAttentionS2`, but not by the compiled kernels, and on a product grid by none of them; expand shared keys and values to the query's batch instead.
* `AttentionS2` passes no weight mask on equal-area input grids, which is exact and lets SDPA use FlashAttention.
* Fixed `DistributedSpectralConvS2` scaling the initial weights of the first local degree on every polar rank; only degree 0 is scaled, as in `SpectralConvS2`.
* New `torch_harmonics.neighborhood` module computing the neighborhood pattern of any `GridS2` directly as contiguous longitude arcs, replacing the DISCO-based precompute neighborhood attention used before.
* Neighborhood attention picks its implementation through backends selected per device, and each layer registers only the buffers its backend reads.
* The DISCO convolutions, serial and distributed, pick their implementation the same way -- tensor-core `regular-kpacked`, the compiled `regular-optimized` kernels on CPU or CUDA, or the torch `regular-reference` -- and register only that backend's psi layout. The kpacked layout is no longer built on devices that cannot run it, and the per-basis-function copy of psi behind the spatial-first input gradient is gone.
* The DISCO kernels read psi in arc form, like neighborhood attention: each (basis function, latitude) row stores its basis function and latitude once and walks contiguous longitude runs `(ring, start, length)` with their values, instead of a basis function, latitude and flat column per nonzero. The gather and the scatter are 1.05-1.67x faster on H100 and GB200 across fp32 and bf16, and psi takes 5-6.5x less memory (47 to 7 MiB for a 721x1440 to 360x720 encoder). Results differ from before by reassociation where a run crosses the seam.
* psi is prepared with torch ops on whatever device the layer is built on, rather than on the host by C++ helpers.
* The DISCO forward paths (plain, fused, save-for-backward, each on the arc kernels or kpacked) are one autograd node, so `fused=True` and the spatial-first input gradient combine with either kernel.
* **Breaking** for direct callers of the compiled DISCO operators: `forward_regular`, `backward_regular` and the `_disco_s2_*_contraction_regular_optimized` ops take psi in arc form (`row_ker, row_lat, seg_off, seg, val_off, vals`); `disco_helpers.preprocess_psi`, `disco_helpers.pack_psi_dense` and the `disco_kernels::_disco_s2_fused_conv_regular_optimized` operator are removed.
* The DISCO CUDA kernels opt in to more than 48 KiB of dynamic shared memory where a row needs it, instead of failing to launch, and the DISCO ops validate their operands in the fake kernels too, so a malformed call fails at trace time under `torch.compile`.
* `DistributedDiscreteContinuousConvS2(fused=True)` no longer requires CUDA.
* Casting a DISCO layer with `.half()` or `.to(dtype)` no longer rounds its filter values to that dtype; they stay in the precision they were built in, as for neighborhood attention.
* `torch.autocast("cpu")` now applies to the fused DISCO path as well.
* **Breaking**: the piecewise-linear filter basis no longer counts points on the edge of a hat, where its value is zero, as part of the support. This changes `basis_norm_mode="support"` and `"modal"` with the piecewise-linear basis, by up to tens of percent per group at the default cutoff, since a basis function covers few quadrature points and edge points (e.g. those due north or south of the output point) carried full weight; the other modes and bases are unchanged. Whether a point landed on an edge or just off it used to depend on rounding.
* DISCO convolutions run on ragged grids such as HEALPix, or a regular grid paired with one, through new `ragged-optimized` (CPU and CUDA) and `ragged-reference` backends; fields on a ragged grid are `(batch, channels, npoints)`.
* `DistributedNeighborhoodAttentionS2` shares the serial forward pass and uses ring backends whose kernels take the serial layout and arc form, walking only the neighbours in each key/value chunk.
* `DistributedNeighborhoodAttentionS2` builds only its rank's slice of the sparsity pattern, so its memory shrinks as ranks are added.
* `DistributedNeighborhoodAttentionS2` raises on `optimized_kernel=False` instead of ignoring it, since it has no reference implementation.
* `DistributedNeighborhoodAttentionS2` has one ring backend for both directions on regular grids, `RingBackend` (`backend.name == "ring"`), which replaces `RingGatherBackend` (`"ring-gather"`) and `RingUpsampleBackend` (`"ring-upsample"`), and one `autograd.Function` for both. The direction only selects the kernels and how the rank's arcs are cut. Results are unchanged; the second backward pass now posts the exchange of the next key/value chunk before its kernel instead of after, so the exchange overlaps the kernel as in the other passes.
* Fixed attention CUDA kernel launches failing when a large channel count needs more than 48 KiB of shared memory.
* Fixed the attention CUDA ops running on the current device rather than their inputs' when a module lives on another GPU.
* The compiled attention operators changed: `forward`/`backward` became `forward_regular`/`backward_regular`, `forward_ragged`/`backward_ragged` were added, the ring operators take arcs, and `split_csr_rows` was removed.
* Grid descriptors give ring colatitudes as `colats` and geographic latitudes as `lats`.
* Grid descriptors carry the quadrature per ring as `colat_weights` (summing to 2) and per point as `quad_weights` (summing to `4*pi`).
* **Breaking**: the default `theta_cutoff` of DISCO and neighborhood attention is one node spacing, `PointSetS2.max_node_spacing`: the larger of the latitude spacing that v0.9.3 uses and the spacing along a ring. It changes from v0.9.3 wherever the spacing along a ring is the larger, e.g. on Gauss grids with `nlon = 2*nlat` and on equiangular grids with `nlon` below about `2*(nlat - 1)`. Neighborhood attention also takes it from the grid with fewer points instead of from the direction of the mapping, which differs only where the two disagree, e.g. a latitude-only upsampling. Pass `theta_cutoff` explicitly to keep the v0.9.3 operator.
* New `truncate_support` returns the default support radius of DISCO and neighborhood attention from the grid descriptor, with override, validation and a warning when the default changed.
* `QuadratureS2` takes any `PointSetS2` and reads its per-point weights, which is also correct on ragged grids.
* Grid resolutions may be any integer type, e.g. `numpy.int64`.
* **Breaking**: the example losses and metrics take a grid descriptor instead of `(nlat, nlon, grid)`.
* **Breaking**: the example models, solvers and `ShallowWaterDataset` take grid descriptors: `grid` replaces `img_size`/`dims` plus a grid name, and `grid_internal` (or `grids_internal`, one per stage, for `SphericalUNet` and `SphericalSegformer`) replaces `scale_factor`.
* **Breaking**: `PdeDataset` is renamed `ShallowWaterDataset`, and its `pde` argument is gone. The class only ever built a `ShallowWaterSolver` -- the `pde` switch had a single branch and raised `NotImplementedError` for anything else -- and the rest of its surface is time-stepping specific (`dt`, `nsteps`, `initial_condition`, `set_initial_condition`), so the general name described an intent the code never had. Datasets here are now named for the equation they solve, pairing with the solver that generates them: `ShallowWaterSolver`/`ShallowWaterDataset`. The module path `torch_harmonics.examples.pde_dataset` is unchanged.
* Fixed `SphericalUNet` convolving its input and output stages on the internal grid type instead of the grid the data lives on.
* The shallow-water solver skips transforms whose results it discards, and its time step is a `forward` that `ShallowWaterSolver.compile()` or `ShallowWaterDataset(compile=True)` can compile.
* **Behaviour change**: `ShallowWaterSolver` keeps its buffers in float64 and casts them at use, like the library's layers, so a time step runs in the precision of the state it is given; moved to a device without float64 such as MPS, the buffers are downcast to float32. `random_initial_condition` and `galewsky_initial_condition` take a `dtype`, by default the default dtype, where they used to follow the solver's, so a float64 solver now returns float32 initial conditions unless asked for float64. Random initial conditions are drawn in the precision of the buffers, so they differ from before for the same seed. `ShallowWaterDataset` no longer casts its solver to float32 but generates float32 initial conditions.
* Fixed `SphereSolver` failing on MPS: its `l`, `lap` and `invlap` buffers were complex128, which a move to MPS cannot downcast. They are now real float64 buffers, downcast to float32 on a move to a device without float64 and cast at use, like `ShallowWaterSolver`'s. **Behaviour change**: `dudtspec` runs in the precision of the state it is given (a complex64 state used to give a complex128 result), and `randspec` draws complex128 coefficients as before, or complex64 once the buffers have been downcast, so `SphereSolver(...).float()` now runs in single precision on the CPU too.
* `Stanford2D3DSDownloader` downloads archives concurrently (`max_workers`), in larger chunks (`chunk_size`), and hashes them while downloading.
* **Breaking**: the example models default to the `"harmonic"` filter basis, the L2-normalized form of the deprecated `"morlet"`, which changes their results; pass `filter_basis_type="morlet"` for the previous behaviour.
* Example `SphericalFourierNeuralOperator`: new optional `layer_scale`, `checkpointing`, `decoder_layers`, `block_inner_skip` and `block_outer_skip`, and `encoder_layers` now takes effect. The example `MLP` takes `num_layers` and builds the encoder and decoder. Defaults and existing checkpoints are unchanged.
* **Breaking**: the `"equiangular-trapezoidal"` grid is renamed `"trapezoidal"` (class `TrapezoidalGrid`), since its nodes are equispaced in `cos(theta)`.
* **Breaking**: `GaussianRandomFieldS2` no longer assumes `nlon = 2 * nlat`.
* New `RegularGridS2.shard()` describes one rank's piece of a grid, and the distributed layers take their decomposition from it; `compute_split_shapes` moved to `torch_harmonics.partition`.
* `DistributedQuadratureS2` builds only its rank's weights and now accepts the `"trapezoidal"` grid.
* The SHT and quadrature layers read nodes and weights from the grid descriptor instead of dispatching on the grid string, with bit-identical results.
* The SHTs warn on a `"trapezoidal"` grid, which does not round-trip, instead of raising.
* Fixed the caching decorator hiding the docstrings and signatures of cached routines.

### v0.9.3

* **Breaking**: the default `theta_cutoff` of `DiscreteContinuousConvS2`, `DiscreteContinuousConvTransposeS2`, `NeighborhoodAttentionS2` and their distributed counterparts is derived from the grid's actual latitude spacing instead of from `nlat` alone, which under-covered the poles on non-equiangular grids. Equiangular grids are unaffected; models trained on other grids change unless `theta_cutoff` is passed explicitly.
* **Breaking**: `DistributedDiscreteContinuousConvS2` gains `polar_mode`, defaulting to `"halo-exchange"`: each polar rank computes only the output rows it owns, so the K-expanded intermediate shrinks with the polar group. Results are unchanged. `polar_mode="reduce-scatter"` restores the old behaviour and is required when the support spans more than the neighbouring rank, which now raises.
* **Breaking**: the distributed SHTs contract over latitudes (forward) or degrees (inverse) as a distributed matmul plus reduce-scatter instead of gathering that axis first. The Legendre coefficients are partitioned over the whole process grid, cutting their per-rank memory by the polar group size, and two of the four all-to-alls per transform are gone. Results now differ from the serial transform by a few float32 ULP of the summands, so comparisons need an absolute tolerance scaled to the tensor's dynamic range.
* **Breaking**: the minimum PyTorch is 2.9; 2.6, 2.7 and 2.8 are no longer supported. The NCCL of 2.6 and 2.7 (2.21, 2.26) crashed or stalled the distributed tests on H100 and B200, and before 2.9 inductor mispredicts strides in the SHTs, so `torch.compile` of `RealSHT`, `InverseRealSHT` and `SpectralConvS2` fails with `assert_size_stride`. All CUDA 12 packages -- `torch-harmonics-cu126`, `-cu128` and `-cu129` -- are now built against PyTorch 2.9.1, like `-cu130`, each for the matching CUDA build of it (`pip install torch==2.9.1` installs the CUDA 12.8 one).
* **Breaking**: fixed the `"bilinear-spherical"` mode of `ResampleS2` and `DistributedResampleS2`, which applied vector interpolation weights to scalar values and could amplify the input without bound. It now interpolates along the shorter arc, identical to `"bilinear"` unless the field contains a phase wrap. Pole expansion for this mode, which averaged angles arithmetically, is fixed as well.
* Wheels: Python 3.13 on every variant and Python 3.14 on the CUDA 13.2 and CPU variants (not on CUDA 12.x or 13.0, whose PyTorch 2.9 cannot `torch.compile` on Python 3.14). New `torch-harmonics-cu132` package (CUDA 13.2, PyTorch 2.12). `torch-harmonics-cuda-latest` moves to CUDA 13.2 and PyTorch 2.14, and the CPU wheel to PyTorch 2.14.
* Added `torch.compile(fullgraph=True)` support to the serial and distributed layers, and fixed SHT compilation failing in inductor with `KeyError: 'complex64'`.
* Added `polar_halo_reduce`, the adjoint of `polar_halo_exchange`, and exported `compute_polar_halo_radius`.
* Improved DISCO CUDA kernel performance: kpacked forward up to 1.28x, backward up to 2.1x on H100 and GB200.
* Reduced DISCO psi memory by storing the sparsity in a blocked-CSR layout instead of padding every row to the global maximum.
* DISCO and neighborhood attention build their sparsity pattern only on the latitude band within `theta_cutoff`: 25x faster at nlat=256, with smaller temporaries. The pattern is unchanged.
* The Legendre recurrences stream over degree, and a distributed rank builds only the block it stores, so peak construction memory drops from `O(nlat^3)` to that block. Values are bitwise unchanged.
* Fixed the cached Legendre tables being rebuilt by every layer: the cache was keyed on a tensor, which hashes by identity. `_precompute_legpoly` and `_precompute_dlegpoly` now take `(nlat, grid)`; arbitrary nodes go through the uncached `legpoly` and the new `dlegpoly`.
* Distributed neighborhood attention backward reduces the key/value gradients with a ring reduce-scatter instead of all-reducing a buffer spanning the global longitude axis, so its memory is now chunk-sized. `DistributedNeighborhoodAttentionS2` also frees the global sparsity buffers once the local ones are built.
* The latitude halo of distributed neighborhood attention is derived from the grid geometry, and raises when it would exceed the smallest local latitude chunk, i.e. when the polar decomposition is too fine for the cutoff.
* The forward SHTs fold the `2*pi` scale into the quadrature weights, and `SpectralConvS2` / `DistributedSpectralConvS2` apply bias and reshape on the real view, removing complex pointwise ops from the hot path.
* Distributed DISCO skips its polar collectives when the polar group holds a single rank.
* Fixed `AccuracyS2` counting ignored samples as true negatives, which inflated the metric toward 1 for any masked target (`ignore_index` defaults to `-100`). Unmasked results are bit-identical.
* Fixed `DiceLossS2` including ignored pixels in the class-zero denominator.
* `CrossEntropyLossS2` and `FocalLossS2` no longer apply a redundant `log_softmax` before `cross_entropy`; results agree to within 2 ULP.
* Fixed `import torch_harmonics` failing on Python 3.14 with PyTorch older than 2.10, which refuses `torch.compile` on that Python: `SpectralConvS2` and `DistributedSpectralConvS2` applied it at class definition. They now fall back to the eager contraction where `torch.compile` is unavailable.
* Fixed single-longitude inputs producing non-finite values and gradients in `ResampleS2` and `DistributedResampleS2`.
* Fixed Gaussian random-field sampling keeping stale dtype or device buffers after module conversions.
* Fixed a DISCO backward launch failure for `nlon_in > 2048` with an integer scale factor of 3 or more.
* Fixed `use_fp32` in the distributed reductions demoting float64 inputs to float32.
* Fixed `trapezoidal_weights` returning float32 weights alongside float64 nodes.
* Fixed a stride mismatch in attention's channel-layout conversions against the registered fake kernel.
* Removed a redundant autocast decorator from the distributed autograd Functions that blocked full-graph compilation.
* Added tests for the loss and metric modules under `torch_harmonics/examples`.
* CI: the serial tests run as build, unit-test and doctest stages against a wheel built with OpenMP, as the released wheels are. The workflow is renamed from "Run local tests" to "Tests". The documentation deploys automatically only on full releases, not on pre-releases. The release wheels are built in one job per variant and Python version, merged per variant afterwards, so no job approaches the 6-hour limit of a hosted runner, with at most two parallel compiles per job, which keeps the CUDA 13 builds within the runner's memory.

### v0.9.2

* Added upsampling support to `DistributedNeighborhoodAttentionS2` (`nlon_out % nlon_in == 0`): new upsample (scatter) ring-step CUDA kernels for forward and backward, matching the serial upsample attention. K/V rotate around the azimuth ring while queries and the softmax state stay local; all three directions (self-attention, downsampling, upsampling) are now supported by the distributed layer.
* Consistent CUDA kernel launch error checking: all attention and DISCO CUDA host wrappers now call `C10_CUDA_KERNEL_LAUNCH_CHECK()` and explicitly include `<c10/cuda/CUDAException.h>` instead of relying on transitive includes.
* Added `benchmarks/` suite covering SHT, DISCO convolution (self and downsampling), and spherical attention (global, neighborhood self, neighborhood cross-resolution) across resolutions, dtypes, and channel counts. Entry point: `python benchmarks/run.py`. Supports baseline CSV comparison for regression tracking in performance PRs.
* Fused DISCO kernel for serial convolution: fuses the sparse psi contraction and weight multiplication into a single autograd region, avoiding the K-expanded intermediate activation in the graph and reducing memory footprint by a factor of K. Enabled via `fused=True` on `DiscreteContinuousConvS2`.
* Distributed DISCO convolution now uses `reduce_scatter` instead of `all_reduce` + `scatter` for the polar reduction, cutting communicated data volume in half.
* Added fused distributed DISCO convolution variant which reduces activation storage.
* Adding WGMMA (tensor core) support to DISCO forward kernels on H100 (SM90) architectures. The kernel will be selected automatically if shapes allow, no specific action from the user is required.
* Improved performance for CPU based attention kernels.
* Fixed autocast on CPU for attention and DISCO: the custom ops registered an autocast kernel only at the `AutocastCUDA` dispatch key, so under `torch.autocast("cpu", ...)` nothing reconciled the inputs. For attention this could hand the kernel an fp32 query alongside fp16/bf16 keys and values, tripping the kernel's dtype check (`v dtype (Half) must match q dtype (Float)`); for DISCO it silently meant CPU autocast had no effect at all. Both now register `AutocastCPU` alongside `AutocastCUDA`. Whether the mismatch surfaced depended on the PyTorch version, so it was invisible on newer builds.
* Fixed stride problems in SHT under torch.compile on CPU.
* Converted all Python assert statements to torch._check for better torch.compile friendliness. All asserts in cosntructors were converted into ValueErrors for streamlined and clear error handling. In C++ and CUDA compiled code, all dynamic asserts were changed to TORCH_CHECK calls.
* Improved performance of distributed attention kernels achieved by splitting the kernel into two different ones for dense and less dense rows. This happens behind the scenes and the distributed attention API is unchanged.
* Improved distributed tests: tests now only print on rank 0 and test states are broadcast to all ranks before being triggered, to ensure clean failure on all ranks in case of failing tests.
* Splitting logic in distributed SHT improved. Now the SHT splits all leading dims up to the spatial dims when performing the all-to-all. It also automatically applies padding if the split tensor dim is smaller than the number of ranks it is split across. Tests were added to cover these cases.
* Fixed `SpectralConvS2` and `DistributedSpectralConvS2` spectral bias handling when input and output channel counts differ.
* Fixed a problem with squeezing singleton dimensions in the `GaussianRandomFieldS2` noise tensor.
* Fixed `AttentionS2` to disable SDPA dropout in eval mode.
* Hardened the 2D3DS example dataset downloader: archives are verified against SHA-256 checksums and tar members which resolve outside the target directory are rejected. Also fixes HTTP error handling, the temporary file location and resuming interrupted downloads, and makes the `2d3ds` extra installable again.
* Pinned the CI build tooling and restricted workflow token permissions to read-only.
* Pull requests run the distributed tests in CI, on CPU with the gloo backend, over process grids of up to 8 ranks. They also run on every merge to main, and coverage now combines the serial and distributed suites, with the distributed modules no longer excluded from it. The coverage badge is published with the workflow's own token, to the `coverage-data` branch, instead of to a gist through a personal access token; pull requests report their coverage, and that of the lines they change, in the job summary.
* **Breaking**: minimum supported Python version is now 3.11, since 3.9 and 3.10 have reached their end of life. No cp39 or cp310 wheels are built anymore.
* **Breaking**: default `basis_norm_mode` for `DistributedDiscreteContinuousConvS2` and `DistributedDiscreteContinuousConvTransposeS2` changed from `"mean"` to `"nodal"` to match the serial `DiscreteContinuousConvS2` / `DiscreteContinuousConvTransposeS2` defaults. Distributed and serial DISCO layers now share the same default normalization unless explicitly overridden.

### v0.9.1

* Fourier-Bessel filter basis; Hann window basis with per-type init factors via `get_init_factors`
* Standardized L2 normalization on the unit disk (harmonic, Zernike, Fourier-Bessel); on a disk of radius R the norm equals R via the Jacobian
* New DISCO basis normalization modes `modal` (mean-subtracted, reduces spectral leakage) and `geometric` (spherical cap area measure)
* Deprecated `basis_norm_mode="individual"` → `"nodal"` and `"area ratio"` → `"geometric"` (old names emit `DeprecationWarning`)
* Faster DISCO sparsity-pattern setup; OpenMP forward/backward kernels with up to ~55x speedup in some configurations
* Cross-attention (`key != value != query`) in `AttentionS2`, `NeighborhoodAttentionS2`, and `DistributedNeighborhoodAttentionS2`
* Serial attention upsampling when `nlon_out % nlon_in == 0`: CPU/CUDA/torch upsample kernels and matching reference
* `DistributedNeighborhoodAttentionS2` for self-attention and downsampling (distributed upsample not yet implemented)
* Optional per-head QK RMS norm (`use_qknorm`) for `AttentionS2` and `NeighborhoodAttentionS2`; shape checks across attention layers
* Fixed Q/K/V projection gain when input dim != embedding dim
* **Breaking**: default `NeighborhoodAttentionS2` scale changed from `1/sqrt(k_channels)` to `1/sqrt(k_channels // num_heads)` to match standard MHA head-dim scaling (`num_heads > 1`)
* Faster Legendre coefficient precomputation for SHT layers
* Differentiable `polar_halo_exchange` and `get_group_neighbors` for distributed attention
* More robust distributed transpose; `_reduce` clones before `all_reduce` for `torch.compile` compatibility
* Fixed Galewsky initial condition NaN from overflow; convolution adapter for mismatched residual channel counts
* Midpoint rule for filter-basis L2 norm integration (O(h^2)); improved `_precompute_convolution_tensor_s2` docstring
* Expanded attention tests (including upsample); new `tests/test_filter_basis.py`; broader layer integrity coverage

### v0.9.0

* New CPU backend (OpenMP-accelerated) for both DISCO convolution and attention layers
* Pre-compiled manylinux wheels for multiple PyTorch and CUDA versions, available on PyPI and pypi.nvidia.com
* Revised truncation logic for the SHT: centralized in new `truncation.py` module, enforcing triangular truncation (`lmax = min(lmax, mmax)`) across all SHT classes. Note: truncation for equiangular/equiangular-trapezoidal grids changed from `nlat` to `(nlat+1)//2`
* SHT performance improvements: contraction dimensions are now transposed to be stride-1 before einsum, and real/imaginary parts are split into separate contiguous tensors
* New `fft.py` wrapper module with proper Hermitian symmetry enforcement in `irfft` and explicit mode truncation in `rfft`
* Full PyTorch 2 custom operator compatibility for DISCO and attention layers using `torch.library` registration, enabling `torch.compile` and `torch.export`
* Restructured DISCO convolution and attention code into proper subpackages (`torch_harmonics/disco/`, `torch_harmonics/attention/`)
* Added double precision support for DISCO convolution
* Fixed Schmidt normalization for derivatives of associated Legendre polynomials
* Fixed up/downsampling in attention layers when input and output shapes differ
* Fixed `GaussianRandomFieldS2` to use `isht.lmax`/`isht.mmax` for compatibility with revised truncation logic
* Distributed module: added shape verification for transpose and gather operations, controllable via `TORCH_HARMONICS_DISTRIBUTED_DEBUG`
* Distributed module: fixed `finalize()` bug where process group was not properly destroyed
* Query functions `torch_harmonics.disco.optimized_kernels_is_available` and `torch_harmonics.attention.optimized_kernels_is_available` for checking optimized layer availability
* Quadrature helper functions `precompute_latitudes` and `precompute_longitudes` are now public API
* added new tests:
    * Comprehensive SHT test suite now covering vector SHT, Schmidt normalization, batch dimensions, and multiple grid types
    * New test suites for `SpectralConvS2`, `QuadratureS2`, `GaussianRandomFieldS2`, and `ResampleS2`
     Enhanced DISCO convolution tests covering different input/output channel counts and double precision
    * Enhanced attention tests with up/downsampling and `opcheck` integration
    * New distributed tests for primitives, quadrature, and spectral convolution
    * Shared test utilities module (`testutils.py`)

### v0.8.2

* Adding Driscoll-Healy (spectral) convolutions
* Adding QuadratureS2 method which allows to integrate a spherical field over one of the supported grids
* Adding tests for QuadratureS2 and Driscoll-Healy spectral convolutions
* Improving setup for distributed tests, refactoring and code re-use for distributed and serial tests
* Decreasing problem sizes for some tests, allowing for faster execution
* Adding an additional caching test based of contents of a torch tensor
* DistributedRealVectorSHT now does truncation correctly, previously this was not guaranteed
* Double precision support for DISCO convolution

### v0.8.1

* Revised the truncation logic for the SHT
* Restructuring torch-harmonics module to streamline usage of the new attention and DISCO layers
* Full PyTorch 2 custom operator compatibility, allowing for exporting models with torch-harmonics layers using torch.export
* Added OpenMP accelerated CPU backend for DISCO and attention layers
* New query functions `torch_harmonics.disco.optimized_kernels_is_available` and `torch_harmonics.attention.optimized_kernels_is_available` for optimized layers availability
* More tests for DISCO and attention layers
* Cleaned up notebooks

### v0.8.0

* Adding spherical attention and spherical neighborhood attention
* Custom CUDA kerneles for spherical neighborhood attention
* New datasets for segmentation and depth estimation on the sphere based on the 2D3DS dataset
* added new spherical architectures and corresponding baselines
    * S2 Transformer
    * S2 Segformer
    * S2 U-Net
* Reorganized examples folder, including new examples based on the 2d3ds dataset
* Added spherical loss functions to examples
* Added plotting module
* Updated docstrings

### v0.7.6

* Adding cache for precomoputed tensors such as weight tensors for DISCO and SHT
* Cache is returning copies of tensors and not references. Users are still encouraged to re-use
  those tensors manually in their models because this will also save memory. However,
  the cache will help with model setup speed.
* Adding test which ensures that cache is working correctly

### v0.7.5

* New normalization mode `support` for DISCO convolutions
* More efficient computation of Morlet filter basis
* Changed default for Morlet filter basis to a Hann window function

### v0.7.4

* New filter basis normalization in DISCO convolutions
* More robust pre-computation of DISCO convolution tensor
* Reworked DISCO filter basis datastructure
* Support for new filter basis types
* Added Zernike polynomial basis on a disk
* Added Morlet wavelet basis functions on a spherical disk
* Cleaning up the SFNO example and adding new Local Spherical Neural Operator model
* Updated resampling module to extend input signal to the poles if needed
* Added slerp interpolation to the resampling module
* Added distributed resampling module

### v0.7.3

* Changing default grid in all SHT routines to `equiangular`
* Hotfix to the numpy version requirements

### v0.7.2

* Added resampling modules for convenience
* Changing behavior of distributed SHT to use `dim=-3` as channel dimension
* Fixing SHT unittests to test SHT and ISHT individually, rather than the roundtrip
* Changing the way custom CUDA extensions are handled

### v0.7.1

* Hotfix to AMP in SFNO example

### v0.7.0

* CUDA-accelerated DISCO convolutions
* Updated DISCO convolutions to support even number of collocation points across the diameter
* Distributed DISCO convolutions
* Fused quadrature into multiplication with the Psi tensor to lower memory footprint
* Removed DISCO convolution in the plane to focus on the sphere
* Updated unit tests which now include tests for the distributed convolutions

### v0.6.5

* Discrete-continuous (DISCO) convolutions on the sphere and in two dimensions
* DISCO supports isotropic and anisotropic kernel functions parameterized as hat functions
* Supports regular and transpose convolutions
* Accelerated spherical DISCO convolutions on GPU via Triton implementation
* Unittests for DISCO convolutions in `tests/test_convolution.py`

### v0.6.4

* Reworking distributed to allow for uneven split tensors, effectively removing the necessity of padding the transformed tensors
* Distributed SHT tests are now using unittest. Test extended to vector SHT versions
* Tests are defined in `torch_harmonics/distributed/distributed_tests.py`
* Base pytorch container version bumped up to 23.11 in Dockerfile

### v0.6.3

* Adding gradient check in unit tests
* Temporary work-around for NCCL contiguous issues with distributed SHT
* Refactored examples and documentation
* Updated SFNO example

### v0.6.2

* Adding github CI
* Changed SHT modules to convert dtype dynamically when computing the SHT/ISHT
* Bugfixes to fix importing examples

### v0.6.1

* Minor bugfixes to export SFNO code
* Readme should now render correctly in PyPI

### v0.6.0

* Added SFNO example
* Added Shallow Water Equations Dataset for SFNO training
* Cleanup of the repository and added PyPI
* Updated Readme

### v0.5.0

* Reworked distributed SHT
* Module for sampling Gaussian Random Fields on the sphere

### v0.4.0

* Computation of associated Legendre polynomials
    * changed algorithm to compute the associated Legendre polynomials for improved stability
* Improved Readme

### v0.3.0

* Vector Spherical Harmonic Transforms
    * projects vector-valued fields onto the vector Spherical Harmonics
    * supports computation of div and curl on the sphere
* New quadrature rules
    * Clenshaw-Curtis quadrature rule
    * Fejér quadrature rule
    * Legendre-Gauss-Lobatto quadrature
* New notebooks
    * complete with differentiable Shallow Water Solver
    * notebook on quadrature and interpolation
* Unit tests
* Refactor of the API

### v0.2.0

* Renaming from torch_sht to torch_harmonics
* Adding distributed SHT support
* New logo

### v0.1.0

* Single GPU forward and backward transform
* Minimal code example and notebook
