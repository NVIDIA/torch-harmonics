# Changelog

## Versioning

### v1.0.0

#### Grids

* **Breaking**: layers take a grid descriptor instead of a resolution and a grid name, e.g. `RealSHT(as_grid("legendre-gauss", nlat=n, nlon=2*n))`, and `grid_in`/`grid_out` when mapping between grids; the old arguments raise a `TypeError`. `as_grid` builds a descriptor by keyword, validated against its type (`grid_params` lists what a type takes). Descriptors form a hierarchy of `PointSetS2` (points and weights), `GridS2` (isolatitude rings) and `RegularGridS2` (rings of equal length), and `require_point_set`, `require_grid` and `require_regular_grid` make an unsupported grid fail at construction. Every layer checks its input shape.
* Descriptors carry `colats`, `lats`, `coords`, `colat_weights` (summing to 2), `quad_weights` (summing to `4*pi`), `ring_weights(dtype)`, `point_weights(dtype)`, `is_equal_area` and `default_sht_degree`. `RegularGridS2.shard()` describes one rank's piece of a grid, from which the distributed layers take their decomposition; `compute_split_shapes` moved to `torch_harmonics.partition`.
* New `HealpixGrid(nside)` (`as_grid("healpix", nside=...)`, `HealpixGrid.from_level(level)`), HEALPix in RING order with flat `(..., npix)` fields. Every layer accepts it, serial and distributed, on either side or both; the distributed layers split it along latitude only into bands of whole rings (`HealpixGridShardS2`), and an azimuth group of more than one rank raises `NotImplementedError`.
* New `Fejer1Grid` (`"fejer1"`), a pole-excluding regular grid with Fejér quadrature. **Breaking**: `"equiangular-trapezoidal"` is renamed `"trapezoidal"` (`TrapezoidalGrid`); the SHTs warn on it, since it does not round-trip, instead of raising.
* New radial grids `GeometricRadialGrid` and `LegendreGaussRadialGrid` (`as_radial_grid`) and `SphericalProductGrid(angular, radial)` for volumetric fields `(..., nr, *angular.shape)`. Every layer acts on each shell alike; `QuadratureVolume` and `DistributedQuadratureVolume` integrate over the volume.
* **Breaking**: the default `theta_cutoff` of DISCO and neighborhood attention is one node spacing, `PointSetS2.max_node_spacing`, the larger of the latitude spacing and the spacing along a ring; it changes from v0.9.3 where the latter is larger (e.g. Gauss grids with `nlon = 2*nlat`). Neighborhood attention also takes it from the grid with fewer points instead of by the direction of the mapping, which changes e.g. a latitude-only upsampling. New `truncate_support` returns it. Pass `theta_cutoff` explicitly to keep the v0.9.3 operator.
* **Breaking**: removed the deprecated aliases `basis_type="morlet"` (use `"harmonic"`, its L2-normalized form; the layers no longer offer the unnormalized basis) and `basis_norm_mode="individual"` and `"area ratio"` (use `"nodal"` and `"geometric"`); they raise a `ValueError` naming the replacement. The layers no longer warn that their default SHT truncation (v0.9.0) or `theta_cutoff` (v1.0.0) changed.
* **Breaking**, renamed or moved since v0.9.3: `lats_in`/`lats_out` are `colats_in`/`colats_out`; `QuadratureS2` moved to `torch_harmonics.integration`; `NeighborhoodAttentionS2.quad_weights` became the backend buffer `ring_weights`; `AttentionS2.log_quad_weights` is `log_point_weights`; `torch_harmonics.legendre.clm` is removed.

#### Spherical harmonic transforms

* **Breaking**: the SHTs take independent, non-inclusive `lmax` and `mmax` and an optional `lmmax` (keeping `l - m < lmmax`), for trapezoidal, rhomboidal and pentagonal truncation; the signature is `(grid, lmax, mmax, lmmax, *, norm, csphase)`. An `mmax`-only call sets `lmax = mmax`, an `lmax`-only call `mmax = lmax`; the default stays triangular. `truncate_sht()` returns the new immutable `SpectralGrid` instead of a tuple, and transforms expose their domains as `grid_in` and `grid_out`.
* **Breaking**: `max_azimuthal_order` is `(nlon + 1) // 2`, so the unrecoverable Nyquist order of an even grid is no longer retained by default (a 64x64 Gauss grid truncates to (32, 32)); grids with `nlon = 2 * nlat` are unaffected. Fixed the normalization of the Nyquist order where it is retained explicitly, serial and distributed.
* Analysis on equiangular and Fejér-1 grids above `max_exact_degree` uses folded Clenshaw–Curtis projection weights (Reinecke, Belkner and Carron 2023), recovering band-limited fields up to `lmax <= nlat - 1` (equiangular) or `nlat` (Fejér-1). Oversized Gauss and Lobatto analysis raises; equiangular and Fejér-1 warn.
* On HEALPix, each ring is Fourier transformed at its own length and phase; synthesis is exact, analysis approximate (about 1e-2 at the default `lmax = 2 * nside`). `RealSHT` and `RealVectorSHT` take `iter=k` Jacobi refinements, reaching about 1e-6 at `iter=3` as healpy's `map2alm`. The distributed SHTs accept HEALPix too; `RingFFT` takes `rings=(rmin, rmax)`.
* The Legendre tables are stored in blocks of orders (`block_size`, default 32 or `$TORCH_HARMONICS_SHT_BLOCK_SIZE`; `None` for one dense table), holding only the degrees each block needs, which roughly halves tables and contraction for a triangular truncation. `weights`, `pct` and `dpct` are read-only properties assembling the dense table; the buffers are `weights_0`, `weights_1`, ...
* The distributed SHTs and `DistributedSpectralConvS2` take `polar_exchange`: `"reduce-scatter"` (default) or `"transpose"`, which moves less data per rank but holds `p` times the Legendre tables (0.55 s instead of 1.8 s for a T170 float64 transform on 4 gloo ranks, gh #393).
* `torch_harmonics.fft.rfft`'s backward keeps only the input length, saving memory, and `irfft` no longer synchronizes with the host; forward-mode autodiff through `rfft` and serial SHT analysis is restored. `rfft` and `irfft` reject keywords other than `norm`.
* The SHTs, their distributed counterparts, `legpoly` and `dlegpoly` reject an unknown `norm` with a `ValueError`; any value other than `"ortho"` and `"schmidt"` used to act as `"unnorm"`. `"four-pi"` is accepted as a synonym of `"unnorm"`, the 4π normalization.
* Fixed the SHTs failing in bfloat16. In float16 and bfloat16 the Legendre contraction runs in the low precision (the autocast dtype, or the input's), while the FFT runs in float32 for bfloat16, and for float16 on HEALPix; bfloat16 coefficients are complex64. The SHT guide tabulates every case.
* Fixed `RealVectorSHT` and `DistributedRealVectorSHT` computing the `1/(l(l+1))` factor in float32, which limited float64 analysis to about 1e-7.
* Documented that `torch.compile` of the float32 vector SHTs can be wrong on PyTorch before 2.13 (inductor on H100 with 2.12); the vector `test_compile` is skipped there.

#### Spectral convolution

* `SpectralConvS2` and `DistributedSpectralConvS2` take `operator_type`: `"complex-degree"` (default, compatible with existing checkpoints), `"driscoll-healy"` (real degree-wise weights) or `"diagonal"` (complex weights per degree and order). Under autocast the channel contraction may run in fp16/bf16 while both SHTs compute in at least fp32. Both accept HEALPix on either side; their `nlat_*`/`nlon_*` attributes are removed (use `grid_in.shape` and `grid_out.shape`), and the printed layer shows `bias` and `polar_exchange`.
* Fixed both layers downcasting float64 inputs, and `DistributedSpectralConvS2` scaling the initial weights of the first local degree on every polar rank instead of degree 0 only.

#### DISCO convolution

* The serial and distributed convolutions pick a backend per device -- tensor-core `regular-kpacked`, the compiled `regular-optimized` kernels on CPU or CUDA, or the torch `regular-reference` -- and register only its psi. Psi is read in arc form (contiguous longitude runs), 1.05-1.67x faster and 5-6.5x smaller, and prepared with torch ops on the layer's device. All forward paths are one autograd node, so `fused=True` combines with either kernel, also on CPU, under CPU autocast, and in `DistributedDiscreteContinuousConvS2`. **Breaking** for direct callers of the compiled operators, which take psi in arc form; `disco_helpers.preprocess_psi`, `disco_helpers.pack_psi_dense` and the fused regular operator are removed.
* New `ragged-optimized` (CPU and CUDA) and `ragged-reference` backends for ragged grids such as HEALPix, `(batch, channels, npoints)`, serial and distributed.
* The weight contractions are batched matmuls instead of `einsum`: up to 5x faster for the transpose input gradient at batch size 1 and 2-28x at batch size 4 on H100 and GB200. With `fused=True` the backward recomputes the intermediate with the forward's kernel, kpacked in fp16/bf16, bitwise as an unfused layer saves it.
* Experimental: a Hankel/Toeplitz tensor-core forward for B200/GB200 and H100 in fp16 and bf16, enabled with `TORCH_HARMONICS_DISCO_ENABLE_HANKEL_KERNEL=1`, 15-25x faster than kpacked on GB200 and 3.8-6.8x on H100.
* **Breaking**: `DistributedDiscreteContinuousConvTransposeS2` takes `polar_mode`. With `"halo-exchange"` (default) a rank borrows the input latitudes that scatter onto its outputs instead of all-gathering the K-expanded intermediate; with `"reduce-scatter"` it reduce-scatters the output, which serves any cutoff. A cutoff reaching past the neighbouring ranks now raises under the default. Both distributed convolutions plan their halo from the latitudes psi actually reaches; `DistributedDiscreteContinuousConvS2.r_lat` is gone.
* **Breaking**: the piecewise-linear basis no longer counts points on the edge of a hat as support, which changes `basis_norm_mode="support"` and `"modal"` with that basis. Fixed the `geometric` normalization to divide by the cap's area fraction, which halves the term where the old denominator was above the minimum scale.
* `ZernikeFilterBasis` computes its radial polynomials with a Jacobi recurrence (its float32 factorials made high degrees wrong, or raised `OverflowError`) and is 2-5x faster to set up; filters with a large `kernel_shape` change.
* Fixed setup with empty filter support, the reference backend rejecting grids with fewer input longitudes than output latitudes, the layers failing on MPS (psi is built in the layer's dtype), `.half()` rounding the filter values, and CUDA launches needing more than 48 KiB of shared memory. The ops validate their operands in the fake kernels too.

#### Attention

* `AttentionS2` and `NeighborhoodAttentionS2` accept any `GridS2` on either side, including HEALPix and mixed pairs, with new compiled CPU and CUDA kernels for ragged grids; neighborhoods are computed as longitude arcs by the new `torch_harmonics.neighborhood` module, and backends are selected per device. `AttentionS2` no longer requires `nlon_in` to be a multiple of `nlon_out`.
* `AttentionS2` uses no mask on equal-area grids, so SDPA can use FlashAttention, and elsewhere asks SDPA for cuDNN first (1.5-1.6x faster under bf16 autocast on GB10), within the backends a caller enabled. Its log-weight mask is shifted to a maximum of 0, which cuts the rounding of the weights under autocast from about 2 to 0.06 ULPs; `log_point_weights` is `(1, 1, 1, npoints)`.
* **Breaking**: both layers have a key bias (`k_bias`) only with `use_qknorm=True`, where it was a no-op otherwise (old checkpoints load, optimizer states do not match); key and value must have the query's batch size; `scale` must be a positive finite number or 0-dimensional tensor.
* Fixed double backward through `NeighborhoodAttentionS2`, kernel launches needing more than 48 KiB of shared memory, and the CUDA ops running on the current device instead of their inputs'. The compiled operators are now `forward_regular`/`backward_regular` and `forward_ragged`/`backward_ragged`, the ring operators take arcs, and `split_csr_rows` is removed.
* New `DistributedAttentionS2`, the distributed global attention, on regular grids split along both axes, HEALPix and product grids. `kv_exchange="all-gather"` (default) gathers keys and values over the spatial group into one SDPA call with everything the serial layer offers; `kv_exchange="ring"` passes them around in blocks, merged by their log-sum-exps with each block's fused kernel, so a rank holds at most four blocks, without dropout or double backward. Both agree with `AttentionS2` up to the order of summation.
* `DistributedNeighborhoodAttentionS2` takes `kv_exchange`: `"ring"` (default) or `"all-gather"`, which trades memory for fewer, larger collectives on regular grids. It accepts HEALPix, borrowing the input rings it needs from its polar neighbours and running the serial ragged backends (CPU or CUDA, also float64 and `optimized_kernel=False`). On regular grids it shares the serial forward, holds only its rank's slice of the neighborhood, uses one ring backend for all directions (`RingBackend`, replacing `RingGatherBackend` and `RingUpsampleBackend`), and refuses `optimized_kernel=False`.
* **Breaking** for models pickled whole: the attention modules are split into `attention.global_attention`, `attention.neighborhood_attention`, `distributed.distributed_global_attention` and `distributed.distributed_neighborhood_attention`. Imports are unchanged, and `state_dict` checkpoints load as before.

#### Distributed

* New `torch_harmonics.distributed.broadcast_parameters(model)`, to call once after building a spatially distributed model: it makes every shared parameter start alike on the ranks that share it, which seeding alone does not, since building a distributed layer can draw a different number of random values on each rank. New `torch_harmonics.distributed.reduce_parameter_gradients(model)`, to call between the backward pass and the optimizer step: it sums every parameter gradient over the spatial ranks that share the parameter, which differs per layer (`DistributedSpectralConvS2`'s weights, for example, are split along the degrees and summed over the azimuth ranks only, or, with `operator_type="diagonal"`, split along the orders as well and not summed), in one all-reduce per process group and dtype. `torch_harmonics.distributed.gradient_reduction(module, name)` returns the rule of a parameter, `"spatial"`, `"polar"`, `"azimuth"` or `None`, for frameworks that reduce the gradients themselves.
* New guide, *Training a model across ranks*, with its example `examples/distributed/train_distributed.py`: a model on a 2 x 2 process grid with data parallelism over two replicas, from the process groups to a checkpoint the serial model loads.
* **Behaviour change**: `init` creates a spatial process group over the polar x azimuth block (`spatial_group()`, with `spatial_group_size`, `spatial_group_rank` and `spatial_rank_grid`), or takes one as `spatial_process_group`, and is therefore a collective over the default group, to be called on every rank and with NCCL after `torch.cuda.set_device`. `finalize` destroys only groups it owns or was given, never the default group.
* New primitives over the spatial group: `reduce_from_spatial_region` and `copy_to_spatial_region` (one all-reduce instead of two, used by the distributed quadratures and the spectral bias), and `gather_from_copy_to_spatial_region` and `reduce_from_scatter_to_spatial_region`; new `gather_from_copy_to_azimuth_region`. New ring transport: `ring_shift` (one batched point-to-point hop, optionally asynchronous with a `RingHandle`) and `ring_chunks`, which walks every rank's chunks around a ring, overlapping each hop with the caller's work.
* The region and transpose primitives take per-rank `shapes_`/`split_shapes_` for uneven splits; fixed the backward of `gather_from_copy_to_polar_region`, `gather_from_copy_to_azimuth_region` and the distributed transposes, which assumed the natural split.
* **Breaking**: `polar_halo_exchange` and `polar_halo_reduce` take a `PolarHaloPlan` instead of a radius (`PolarHaloPlan.symmetric(r_lat, rank, size)` for the old behaviour, `PolarHaloPlan.from_needs` for uneven ranges) and a `lat_dim`; `polar_halo_reduce` no longer takes `nlat_local`. A zero-width halo posts no messages.
* Fixed double backward through the distributed layers: every communication primitive's backward calls its adjoint, so gradient penalties through the distributed DISCO convolutions and SHTs match the serial layers. The ring backend of `DistributedNeighborhoodAttentionS2` raises under `create_graph=True` instead.

#### Resampling, quadrature and random fields

* New `DistributedGaussianRandomFieldS2`, the distributed counterpart of `GaussianRandomFieldS2`: it synthesizes the serial layer's samples with the distributed inverse SHT and returns each rank's piece, on regular grids and HEALPix. Drawn coefficients come from the first rank of the spatial group, so the ranks agree however they are seeded. `GaussianRandomFieldS2` is exported as `torch_harmonics.GaussianRandomFieldS2`.
* `ResampleS2` and `DistributedResampleS2` accept HEALPix on either side, interpolating each output point from the two bracketing points on each of the two bracketing rings; pairs of regular grids keep the separable path. `DistributedResampleS2` splits all leading dimensions and pads them when fewer than the ranks.
* Fixed `ResampleS2` and `DistributedResampleS2` rounding their weights to float32 (limiting float64 data to about 1e-9), `"bilinear-spherical"` rounding small angular differences to zero, and fp16 overflow in the distributed pole expansion.
* **Behaviour change**: `QuadratureS2` takes any `PointSetS2`; it and `DistributedQuadratureS2` keep their weights in float64 and cast them at use, so float64 fields integrate with float64 weights. On a device without float64 (MPS), these layers and the SHTs downcast their weights instead of failing.
* **Breaking**: `GaussianRandomFieldS2`'s `sigma` is the pointwise standard deviation (default 1.0): the Matérn spectrum is normalized so that the variance is `sigma**2` whatever `alpha`, `tau`, `radius` and the truncation, and synthesized orthonormally, so that it is the samples' angular power spectrum. `sigma=None` and the `alpha > 1` requirement are gone. Rebuild the layer rather than loading an old `sqrt_eig` buffer.
* **Breaking**: `GaussianRandomFieldS2` samples are isotropic: orders `m > 0` carried twice the power of `m = 0`. Samples for a given seed change, and since `sqrt_eig` is a persistent buffer, a checkpoint from before restores the old scaling. It no longer assumes `nlon = 2 * nlat`, accepts HEALPix, has no `nlat` and `nlon` attributes, and computes its spectrum in its own dtype rather than the default one.

#### Tables and caching

* Identical layers share their precomputed tables (SHT Legendre and projection weights, DISCO and neighborhood-attention backend state, attention point weights) through a weak process-wide registry, `torch_harmonics.cache.shared_table`, one copy per configuration, device and dtype; deleting a model frees them. Eight identical SHT pairs on a 181x360 grid take 24 instead of 192 MB.
* **Behaviour change**: shared tables are read-only, so writing into one in place changes it for every layer sharing it; the precompute routines return the shared table and lose `cache_info`/`cache_clear`. Fixed the caching decorator hiding docstrings and signatures.

#### Examples

* **Breaking**: the example models, solvers, losses, metrics and `ShallowWaterDataset` take grid descriptors (`grid`, `grid_internal`/`grids_internal`) instead of resolutions, grid names and scale factors. `PdeDataset` is renamed `ShallowWaterDataset`, without its `pde` argument.
* **Breaking**: `SphericalFourierNeuralOperator` and `LocalSphericalNeuralOperator` use the library's `SpectralConvS2` instead of the copy in `torch_harmonics.examples.models._layers`, which is removed along with its unused `operator_type` options (the module's other helpers stay). Outputs agree with carried-over weights, but checkpoints do not load: the spectral weights are now `(groups, in, out, lmax)`. SFNO gains `layer_scale`, `checkpointing`, `decoder_layers`, `block_inner_skip` and `block_outer_skip`, and the example `MLP` takes `num_layers`.
* **Breaking**: the example models default to the `"harmonic"` filter basis, which changes their results.
* **Breaking**: the Ginzburg–Landau solver holds separate spectra for the real and imaginary fields and uses the cubic term `|u|²u`.
* **Behaviour change**: `ShallowWaterSolver` and `SphereSolver` keep their buffers in float64 and run in the precision of their state (downcast on MPS, where `SphereSolver` used to fail). `random_initial_condition` and `galewsky_initial_condition` take a `dtype` that defaults to `torch.get_default_dtype()` rather than the solver's precision, so pass `dtype=torch.float64` for float64 initial conditions; `SphereSolver.randspec` follows the solver's buffers. The shallow-water time step skips unused transforms and can be compiled.
* New radial Poisson solver, `RadialPoissonSolver` and `RadialPoissonDataset`, for `lap u = f` on `(0, inf) x S2` and `[R, inf) x S2`, with the tutorial `notebooks/poisson_equation.ipynb`.
* Fixed `W11LossS2` and `NormalLossS2` (derivative on the actual nodes, the L1 term, per-sample masks), `L2LossS2`'s gradient at an exact fit, `DiceLossS2` on ignored samples, the FFT2 wrappers' mode truncation, and `SphericalUNet` convolving on the internal grid type. `get_quadrature_weights(tile=False)` raises on irregular grids; `plot_sphere` takes a `grid` and draws HEALPix; `Stanford2D3DSDownloader` downloads concurrently.
* **Breaking**: `SphericalSegformer` no longer takes `mlp_ratio`, nor its `TransformerBlock` `mlp_hidden_channels`, which had no effect: the Mix FFNs and upsamplers mix channels with 1x1 convolutions. `SphericalTransformer` no longer takes `hard_thresholding_fraction`, which it never used.
* **Behaviour change**: the SFNO and LSNO blocks halve the gain of their MLP's initialization for an identity outer skip, as for a linear one, instead of for an identity inner skip. `FocalLossS2` takes the focusing factor from the predicted probability of the true class, so class weights and label smoothing no longer enter it; without them the loss is unchanged.
* Fixed the example models with the `"zernike"` and `"fourier-bessel"` filter bases; `DiscreteContinuousDecoder`'s `bias`, the `LayerNorm` wrapper's `eps`, Segformer's `mlp_bias` and its upsamplers' activation, which were ignored; `DropPath()` in training; `no_weight_decay`, which named no actual parameter; the SFNO block's error for an unknown norm; `ShallowWaterSolver.dimensionless`, which shifted every coefficient of the geopotential instead of its mean; and the maxima and per-channel RGB and depth statistics that `Stanford2D3DSDownloader.convert_dataset` stores. The LSNO block refuses a linear outer skip it cannot add, the metrics and `DiceLossS2` an unknown `mode`, `ShallowWaterDataset` an unknown initial condition, and `SphericalSegformer` an attention dropout rate in neighborhood mode, which it ignored. `StanfordSegmentationDataset.set_return_index` takes effect, and `GreensOperator` is exported from `torch_harmonics.examples`. `ShallowWaterSolver.random_initial_condition` takes `lmax_ic`, the number of degrees and orders of its random spectrum, which was fixed at the default, 120.

#### Packaging

* Wheels: `torch-harmonics-cuda-latest` moves to CUDA 13.4 and PyTorch 2.15, and the CPU wheel to PyTorch 2.15. New Python 3.15 wheels on these two variants (not on the CUDA 12.x, 13.0 and 13.2 variants, whose PyTorch 2.9 and 2.12 do not support Python 3.15).
* `torch-harmonics-cu132` has no Hankel/Toeplitz forward on B200/GB200 and B300/GB300: the ptxas of CUDA 13.2 cannot compile it, so the CUDA 13.2 build leaves it out. With `TORCH_HARMONICS_DISCO_ENABLE_HANKEL_KERNEL=1` there, the DISCO forward warns once and uses the kpacked kernel. Every other CUDA wheel, `torch-harmonics-cuda-latest` included, has it, and the cu132 wheel keeps it on H100.

#### Tests and documentation

* `benchmarks/run.py`: `--save-csv` and `--save-json` refuse an existing file instead of silently truncating it (which wiped the other architectures' rows of the reference CSV). `--overwrite` replaces it; `--update` updates an existing CSV, replacing the rows this run measured, by benchmark and architecture, appending new ones and keeping the rest. Checked before the run.
* TF32 is switched off once per session in `tests/conftest.py`; the test files have no `unittest.main()` and are run with pytest.
* The README and the guides describe HEALPix support and its latitude-only decomposition, the SHT's reduce-scatter scheme, and the K/V exchanges of the distributed attention layers.
* New API page *Examples*: the example models, PDE solvers and their datasets in `torch_harmonics.examples`, marked as reference implementations outside the stable API.
* New distributed benchmarks, `benchmarks/run_distributed.py`: the distributed SHT, inverse SHT and spectral convolution in both `polar_exchange` modes, on the polar x azimuth decomposition of the launch, with the slowest rank's time and the buffer and peak memory per rank, written to a CSV of their own.

### v0.9.4

* Fixed `DiscreteContinuousConvS2`, `DiscreteContinuousConvTransposeS2` and their distributed counterparts merging consecutive filter basis functions into one when one ends on the output row the next starts on: all of them were then applied as the first, and the others contributed nothing. This always happens when there is a single output latitude, so in particular for a distributed DISCO convolution whose polar decomposition leaves a rank one output latitude (e.g. a 4 x 9 output on 4 polar ranks), which returned wrong results.
* Fixed the latitude halo exchange of `DistributedDiscreteContinuousConvS2` with a halo radius of 0, i.e. when the filter support stays within a rank's own input rows. It sent the rank's whole input band against a zero-row receive, a mismatched point-to-point transfer that NCCL is free to deliver into the next halo exchange on the polar group, corrupting a later layer. The exchange is now skipped when there is nothing to exchange.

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
