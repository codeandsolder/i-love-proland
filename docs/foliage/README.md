# Procedural foliage

Procedural trees and foliage hierarchies built into **i-love-proland**, independent of
wgpu or a particular game engine.

The representation is built once from deterministic seeds (or fitted from source
assets) and tessellated at a given projected-size/error target. Every LOD shares
the same physical bounds. Tree identities, collision and world placement remain
the caller's responsibility.

- Pure Rust, no external dependencies, no unsafe.
- Deterministic stems and foliage clusters, with explicit input and size validation.
- Conservative fixed envelopes; hierarchical canopy aggregation at coarser LOD.
- Screen-space radial stem tessellation and pruning of subpixel woody geometry.
- An authored-tree entry point using Plant::from_parts.
- Standalone mesh output with positions, normals, UVs and RGBA colors.
- Source-space coordinate normalization and GPU upload handled in i-love-proland.

This is a **new geometry generator**. It does not yet reconstruct the actual
Parallax OakTree skeleton or preserve its authored leaf textures; the existing
source assets remain the visual reference until that validation is completed.

See [architecture.md](architecture.md) for the LOD and stability contract.

## Licensing

Dual-licensed under MIT or Apache-2.0, at your option. See the repository's [MIT](../../LICENSE-MIT) and [Apache-2.0](../../LICENSE-APACHE) licenses.

## Source-fitted tree LOD

Original models can be fitted without importing an engine-specific parser:
pass transformed material-specific XYZ positions and triangle indices in
SourceSurface slices. SourceFit::fit recovers connected woody segments and
every original foliage card, including its exact material and triangle indices.
Provide the source normalization center/radius as SourceFrame when available.
Plant.required_culling_radius() provides the separate conservative bound for
the fitted proxy geometry.

The same Plant can return spatially clustered foliage for multiple projected
sizes via foliage_clusters(ScreenLod). Clusters have a hard configurable
budget and stable original-card indices suitable for directional source-texture
impostor baking; octahedral meshes are diagnostic solid-color proxies, not
texture-preserving final art. See [source-fitting.md](source-fitting.md).

For excurrent trees, `WhorledConifer` generates a single central leader
with successively shorter radial branch whorls and overlapping needle-cluster
envelopes. Its independent parameters describe crown base, taper, whorl
count and branch elevation rather than reusing broadleaf branching depth.
The result is an ordinary immutable `Plant` and uses the same nested
module and mesh LOD algorithms, source identity and physical bounds.
