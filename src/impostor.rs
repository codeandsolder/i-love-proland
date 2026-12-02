//! Actual instanced source-mesh and multi-angle impostor rendering.
//! Consumes compacted GPU buffers without reading back their contents.

use crate::gpu::{
    CandidatePatch, CompactedBin, CompactionPipeline, GpuCompactor, GpuView, IndexedDraw, MeshLods,
    PackedInstance,
};
use crate::{
    Error, Result,
    atlas_bake::to_byte,
    billboard::Billboard,
    canopy_card::CanopyTexture,
    material::{linear_to_srgb, srgb_to_linear},
    wind::{WindFrame, WindParameters},
};
use wgpu::util::DeviceExt;

pub const AZIMUTH_VIEWS: u32 = 8;
pub const ELEVATION_VIEWS: u32 = 4;

const SHADER: &str = concat!(
    include_str!("gpu_instance.wgsl"),
    include_str!("impostor.wgsl"),
    include_str!("module.wgsl")
);

/// Source geometry normalized to a unit-radius sphere at the object center.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TreeVertex {
    pub position: [f32; 4],
    /// Unit source-space surface normal (w is padding).
    pub normal: [f32; 4],
    pub color: [f32; 4],
    /// Source UVs are normalized texture coordinates (may repeat outside 0..1).
    pub uv: [f32; 2],
}

impl TreeVertex {
    #[must_use = "Reject invalid normals before baking or uploading geometry"]
    pub fn valid_normal(normal: [f32; 4]) -> bool {
        let length_squared: f32 = normal[..3].iter().map(|x| x * x).sum();
        normal.iter().all(|x| x.is_finite()) && (length_squared - 1.0).abs() < 0.001
    }

    /// Validate floating-point source-material color, not a normalized
    /// vertex attribute: linear RGB multipliers may legitimately exceed 1.
    /// The alpha channel remains ordinary fractional coverage.
    #[must_use = "Check the result before accepting a material color"]
    pub fn valid_color(color: [f32; 4]) -> bool {
        color[..3].iter().all(|c| c.is_finite() && *c >= 0.0)
            && color[3].is_finite()
            && (0.0..=1.0).contains(&color[3])
    }
}

/// Cloning shares the immutable GPU vertex and index buffers.
#[derive(Clone)]
pub struct TreeMesh {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
}

impl TreeMesh {
    /// # Errors
    /// Rejects missing triangles, invalid index values or non-finite vertices.
    pub fn new(device: &wgpu::Device, vertices: &[TreeVertex], indices: &[u32]) -> Result<Self> {
        if vertices.is_empty() || indices.is_empty() || !indices.len().is_multiple_of(3) {
            return Err(Error::InvalidConfiguration(
                "tree mesh requires triangle geometry",
            ));
        }
        if vertices.iter().any(|v| {
            !v.position.iter().all(|p| p.is_finite())
                || !v.uv.iter().all(|p| p.is_finite())
                || !TreeVertex::valid_color(v.color)
                || !TreeVertex::valid_normal(v.normal)
        }) || indices
            .iter()
            .any(|i| usize::try_from(*i).map_or(true, |i| i >= vertices.len()))
        {
            return Err(Error::InvalidConfiguration(
                "invalid tree mesh vertex/index",
            ));
        }
        let index_count = u32::try_from(indices.len()).map_err(|_| Error::IndexOverflow)?;
        let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland source mesh"),
            contents: bytemuck::cast_slice(vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland source index buffer"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Ok(Self {
            vertex,
            index,
            index_count,
        })
    }

    #[must_use = "Use the index count when issuing indexed draws"]
    pub const fn index_count(&self) -> u32 {
        self.index_count
    }
}

/// One 64-byte source-space module for vertex expansion. The first two
/// float4 records contain normalized geometry, and the third is linear RGBA.
///
/// Kind 0 = an inert padding slot, 1 = tapered branch, 2 = canopy.
/// For branches, `origin_radius` is (start XYZ, base radius), `extent_radius`
/// is (end XYZ, tip radius). For canopy, `origin_radius` is (center XYZ, half
/// width X), `extent_radius` is (half height Y, half depth Z, 0, 0).
/// Metadata contains kind, immutable source component ID, original card count
/// for canopy, and one reserved zero word. GPU reads the complete value; all
/// records occupy 64 bytes even when different variants have varying lengths.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuModule {
    pub origin_radius: [f32; 4],
    pub extent_radius: [f32; 4],
    pub color: [f32; 4],
    pub metadata: [u32; 4],
}

/// Resident, padded collection of physical source variants at one mesh LOD.
///
/// Multiple visual seed variants may share the same persistent source variant
/// ID. The selected dense slot in `PackedInstance::render_model` must map
/// back to its source ID; the object's original ID and placement never change.
#[derive(Clone)]
pub struct TreeModules {
    buffer: wgpu::Buffer,
    index: wgpu::Buffer,
    index_count: u32,
    variant_count: u32,
    variant_ids: Vec<u64>,
    modules_per_variant: u32,
    canopy: CanopyTexture,
    uniforms: wgpu::Buffer,
}

impl TreeModules {
    /// Upload an already compiled, equally padded per-variant module bank.
    ///
    /// # Errors
    /// Rejects mismatched dimensions, invalid module records and device
    /// storage or indirect index limits.
    pub fn new(
        device: &wgpu::Device,
        data: &[GpuModule],
        variant_ids: Vec<u64>,
        modules_per_variant: u32,
        canopy: &CanopyTexture,
    ) -> Result<Self> {
        let variants = u32::try_from(variant_ids.len()).map_err(|_| Error::IndexOverflow)?;
        let size = u64::from(variants)
            .checked_mul(u64::from(modules_per_variant))
            .ok_or(Error::IndexOverflow)?;
        let indices = modules_per_variant
            .checked_mul(12)
            .ok_or(Error::IndexOverflow)?;
        let bytes = size
            .checked_mul(core::mem::size_of::<GpuModule>() as u64)
            .ok_or(Error::IndexOverflow)?;
        let limits = device.limits();
        if variants == 0
            || modules_per_variant == 0
            || usize::try_from(size).ok() != Some(data.len())
            || bytes > limits.max_storage_buffer_binding_size
            || bytes > limits.max_buffer_size
            || indices == 0
            || data.iter().any(|m| {
                m.metadata[0] > 2
                    || m.metadata[3] != 0
                    || !m.origin_radius.iter().all(|v| v.is_finite())
                    || !m.extent_radius.iter().all(|v| v.is_finite())
                    || !TreeVertex::valid_color(m.color)
                    || match m.metadata[0] {
                        0 => {
                            m.origin_radius
                                .iter()
                                .chain(m.extent_radius.iter())
                                .chain(m.color.iter())
                                .any(|v| v.to_bits() != 0)
                                || m.metadata != [0; 4]
                        }
                        1 => m.origin_radius[3] <= 0.0 || m.extent_radius[3] <= 0.0,
                        2 => {
                            m.origin_radius[3] <= 0.0
                                || m.extent_radius[0] <= 0.0
                                || m.extent_radius[1] <= 0.0
                                || m.metadata[2] == 0
                        }
                        _ => true,
                    }
            })
        {
            return Err(Error::InvalidConfiguration(
                "invalid padded foliage module bank or GPU storage limit",
            ));
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland immutable procedural module bank"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vertex_indices = (0..indices).collect::<Vec<_>>();
        let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland procedural module topology indices"),
            contents: bytemuck::cast_slice(&vertex_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland procedural module stride"),
            contents: bytemuck::cast_slice(&[modules_per_variant, variants, 0_u32, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        Ok(Self {
            buffer,
            index,
            index_count: indices,
            variant_count: variants,
            variant_ids,
            modules_per_variant,
            canopy: canopy.clone(),
            uniforms,
        })
    }

    #[must_use = "Use the module bank variant count to validate resident instances"]
    pub const fn variant_count(&self) -> u32 {
        self.variant_count
    }
    #[must_use = "Match every GPU render slot to its canonical source variant"]
    pub fn variant_ids(&self) -> &[u64] {
        &self.variant_ids
    }
    #[must_use = "Use module count when preparing compatible indexed LOD draws"]
    pub const fn index_count(&self) -> u32 {
        self.index_count
    }
    #[must_use = "Use compact descriptors for GPU storage accounting"]
    pub const fn modules_per_variant(&self) -> u32 {
        self.modules_per_variant
    }
}

/// One physical material has either authored triangles or a compact procedural
/// module bank. Both use the same canonical candidate list and LOD compactor.
#[derive(Clone)]
pub enum TreeGeometry {
    Mesh(TreeMesh),
    Modules(TreeModules),
}

impl TreeGeometry {
    #[must_use = "Use the selected geometry's indexed draw count"]
    pub const fn index_count(&self) -> u32 {
        match self {
            Self::Mesh(mesh) => mesh.index_count(),
            Self::Modules(modules) => modules.index_count(),
        }
    }
}

/// Linear row-major atlas: eight azimuth views times four elevation views.
/// Each square tile has its own padding to prevent neighbouring view bleed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasImage {
    tile_size: u32,
    gutter: u32,
    rgba: Vec<u8>,
    normals_rgba: Vec<u8>,
}

/// An angular image and its physical scale relative to the common mesh
/// normalization frame. The anchor remains shared across every visual tier.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelAtlas {
    pub variant_id: u64,
    pub image: AtlasImage,
    pub radius_scale: f32,
}

impl AtlasImage {
    /// # Errors
    /// Rejects inconsistent image byte lengths and inadequate tile padding.
    pub fn new(tile_size: u32, gutter: u32, rgba: Vec<u8>, normals_rgba: Vec<u8>) -> Result<Self> {
        if !(8..=512).contains(&tile_size)
            || gutter == 0
            || u64::from(gutter) * 4 >= u64::from(tile_size)
        {
            return Err(Error::InvalidConfiguration(
                "invalid impostor tile size/gutter",
            ));
        }
        let pixels =
            u64::from(tile_size).pow(2) * u64::from(AZIMUTH_VIEWS) * u64::from(ELEVATION_VIEWS) * 4;
        if usize::try_from(pixels).ok() != Some(rgba.len())
            || normals_rgba.len() != rgba.len()
            || !rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(normals_rgba.as_chunks::<4>().0)
                .all(|(a, b)| a[3] == b[3])
        {
            return Err(Error::InvalidConfiguration(
                "impostor atlas RGBA length mismatch",
            ));
        }
        Ok(Self {
            tile_size,
            gutter,
            rgba,
            normals_rgba,
        })
    }

    #[must_use = "Use the atlas width for texture allocation and addressing"]
    pub const fn width(&self) -> u32 {
        self.tile_size * AZIMUTH_VIEWS
    }

    #[must_use = "Use the atlas height for texture allocation and addressing"]
    pub const fn height(&self) -> u32 {
        self.tile_size * ELEVATION_VIEWS
    }

    #[must_use = "Use the tile size when addressing a view in the atlas"]
    pub const fn tile_size(&self) -> u32 {
        self.tile_size
    }

    #[must_use = "Use the gutter when sampling the padded atlas tile"]
    pub const fn gutter(&self) -> u32 {
        self.gutter
    }

    #[must_use = "Use the returned texels when uploading the atlas"]
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Linear source-normal XYZ mapped from [-1,1] to [0,1], and the
    /// identical coverage in alpha. Filtering is coverage-weighted.
    #[must_use = "Use the paired normal plane for directional impostor lighting"]
    pub fn normals_rgba(&self) -> &[u8] {
        &self.normals_rgba
    }

    /// Upload the ordinary single-source angular atlas. Authored trees use
    /// the same view at all object IDs; no local seed catalogue is needed.
    ///
    /// # Errors
    /// Rejects a device that cannot hold all angular views.
    pub fn upload(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<AtlasTexture> {
        Self::upload_layers(device, queue, &[self], None, vec![1.0])
    }

    /// Upload one independently baked angular atlas per dense visual form.
    /// The sequence and canonical IDs must agree with the procedural module
    /// bank. Repeated canonical IDs are valid for different visual seeds.
    ///
    /// # Errors
    /// Rejects empty or mismatched atlas dimensions, insufficient GPU texture
    /// layers, or texture-array and byte-count overflows.
    pub fn upload_variants(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        variants: &[ModelAtlas],
    ) -> Result<AtlasTexture> {
        let images = variants
            .iter()
            .map(|model| &model.image)
            .collect::<Vec<_>>();
        let ids = variants
            .iter()
            .map(|model| model.variant_id)
            .collect::<Vec<_>>();
        let scales = variants
            .iter()
            .map(|model| model.radius_scale)
            .collect::<Vec<_>>();
        Self::upload_layers(device, queue, &images, Some(ids), scales)
    }

    fn upload_layers(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        images: &[&Self],
        variant_ids: Option<Vec<u64>>,
        radius_scales: Vec<f32>,
    ) -> Result<AtlasTexture> {
        let first = images
            .first()
            .ok_or(Error::InvalidConfiguration("empty impostor atlas source"))?;
        let limits = device.limits();
        let side = first.tile_size - 2 * first.gutter;
        let layers_per_model = AZIMUTH_VIEWS * ELEVATION_VIEWS;
        let models = u32::try_from(images.len()).map_err(|_| Error::IndexOverflow)?;
        let layers = models
            .checked_mul(layers_per_model)
            .ok_or(Error::IndexOverflow)?;
        if images
            .iter()
            .any(|image| image.tile_size != first.tile_size || image.gutter != first.gutter)
            || radius_scales.len() != images.len()
            || radius_scales
                .iter()
                .any(|scale| !scale.is_finite() || *scale <= 0.0)
            || side > limits.max_texture_dimension_2d
            || layers > limits.max_texture_array_layers
        {
            return Err(Error::InvalidConfiguration(
                "impostor variant atlas shape or GPU texture limit mismatch",
            ));
        }
        let upload = |format, srgb| -> Result<_> {
            let mut data = Vec::new();
            let mut mip_level_count = 0;
            for image in images {
                let pixels = if srgb {
                    image.rgba()
                } else {
                    image.normals_rgba()
                };
                let (levels, bytes) = image.isolated_mips(pixels, srgb);
                mip_level_count = levels;
                data.try_reserve(bytes.len())
                    .map_err(|_| Error::IndexOverflow)?;
                data.extend_from_slice(&bytes);
            }
            let texture = device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("i-love-proland per-variant filtered angular foliage views"),
                    size: wgpu::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: layers,
                    },
                    mip_level_count,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &data,
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            Ok((texture, view))
        };
        let (color, view) = upload(wgpu::TextureFormat::Rgba8UnormSrgb, true)?;
        let (normal, normal_view) = upload(wgpu::TextureFormat::Rgba8Unorm, false)?;
        let scale_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland per-model impostor radius scales"),
            contents: bytemuck::cast_slice(&radius_scales),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(AtlasTexture {
            _color: color,
            view,
            variant_ids,
            radius_scales,
            scale_buffer,
            _normal: normal,
            normal_view,
        })
    }

    /// Crop the duplicated atlas gutters. Each output texel is the exact
    /// area average of the original content in linear premultiplied RGBA,
    /// including arbitrary (non-power-of-two and odd) source dimensions.
    /// Derive every level from the unquantized base, never from a quantized
    /// intermediate. No angular neighbours can contribute to a view's mip.
    fn isolated_mips(&self, pixels: &[u8], srgb: bool) -> (u32, Vec<u8>) {
        let side = self.tile_size - 2 * self.gutter;
        let pitch = self.width() as usize;
        let levels = side.bit_width();
        let mut data = Vec::new();
        let mut linear = [0.0; 256];
        for (slot, byte) in linear.iter_mut().zip(0..=u8::MAX) {
            *slot = if srgb {
                srgb_to_linear(byte)
            } else {
                f32::from(byte) / 255.0
            };
        }
        let mut base = Vec::with_capacity((side * side) as usize);
        for elevation in 0..ELEVATION_VIEWS {
            for azimuth in 0..AZIMUTH_VIEWS {
                base.clear();
                let x0 = azimuth * self.tile_size + self.gutter;
                let y0 = elevation * self.tile_size + self.gutter;
                for y in y0..y0 + side {
                    for x in x0..x0 + side {
                        let i = 4 * (y as usize * pitch + x as usize);
                        let p = &pixels[i..i + 4];
                        let a = f32::from(p[3]) / 255.0;
                        base.push([
                            linear[p[0] as usize] * a,
                            linear[p[1] as usize] * a,
                            linear[p[2] as usize] * a,
                            a,
                        ]);
                    }
                }
                for level in 0..levels {
                    append_area_mip(&base, side, side >> level, &mut data, srgb);
                }
            }
        }
        (levels, data)
    }
}

// Coordinates use exact integer overlap lengths in units of 1/dest_side
// of an original texel. Each output square has total weight source_side².
fn append_area_mip(
    base: &[[f32; 4]],
    source_side: u32,
    dest_side: u32,
    data: &mut Vec<u8>,
    srgb: bool,
) {
    let norm = f64::from(source_side).powi(2).recip();
    for y in 0..dest_side {
        let y0 = y * source_side;
        let y1 = y0 + source_side;
        for x in 0..dest_side {
            let x0 = x * source_side;
            let x1 = x0 + source_side;
            let mut sum = [0.0_f64; 4];
            for sy in y0 / dest_side..y1.div_ceil(dest_side) {
                let wy = y1.min((sy + 1) * dest_side) - y0.max(sy * dest_side);
                for sx in x0 / dest_side..x1.div_ceil(dest_side) {
                    let wx = x1.min((sx + 1) * dest_side) - x0.max(sx * dest_side);
                    let weight = f64::from(wx * wy);
                    let p = base[(sy * source_side + sx) as usize];
                    for (sum, channel) in sum.iter_mut().zip(p) {
                        *sum = weight.mul_add(f64::from(channel), *sum);
                    }
                }
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "normalized area averages are converted to the f32 color transfer function before 8-bit quantization"
            )]
            let average = sum.map(|v| (v * norm) as f32);
            let encode = |v| to_byte(if srgb { linear_to_srgb(v) } else { v });
            data.extend_from_slice(&[
                encode(average[0]),
                encode(average[1]),
                encode(average[2]),
                to_byte(average[3]),
            ]);
        }
    }
}

/// Owns the texture used by a live GPU renderer.
pub struct AtlasTexture {
    _color: wgpu::Texture,
    view: wgpu::TextureView,
    variant_ids: Option<Vec<u64>>,
    radius_scales: Vec<f32>,
    scale_buffer: wgpu::Buffer,
    _normal: wgpu::Texture,
    normal_view: wgpu::TextureView,
}

/// Explicit camera-relative projection. The application owns view rotation.
#[derive(Clone, Copy, Debug)]
pub struct TreeCamera {
    projection: [[f32; 4]; 4],
    forward: [f32; 3],
    wind: Option<WindFrame>,
    eye: [f32; 3],
    sun: [f32; 3],
}

impl TreeCamera {
    /// # Errors
    /// Rejects non-finite camera matrices or a non-unit forward vector.
    pub fn new(projection: [[f32; 4]; 4], forward: [f32; 3]) -> Result<Self> {
        if projection.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidConfiguration("non-finite tree projection"));
        }
        let length_squared: f32 = forward.iter().map(|v| v * v).sum();
        if !length_squared.is_finite() || (length_squared - 1.0).abs() > 1e-4 {
            return Err(Error::InvalidConfiguration("invalid tree camera forward"));
        }
        Ok(Self {
            projection,
            forward,
            wind: None,
            eye: [0.0; 3],
            sun: [0.64, 0.60, 0.48],
        })
    }

    /// Set the camera eye in the resident local frame. Match the
    /// classification view's eye; the clip projection stays relative.
    ///
    /// # Errors
    /// Rejects nonfinite eye coordinates.
    pub fn with_eye(mut self, eye: [f32; 3]) -> Result<Self> {
        if !eye.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidConfiguration("nonfinite tree camera eye"));
        }
        self.eye = eye;
        Ok(self)
    }

    /// Direction towards the shared directional sun in resident-local space.
    /// # Errors
    /// Rejects nonfinite or non-unit directions.
    pub fn with_sun(mut self, direction: [f32; 3]) -> Result<Self> {
        let length_squared: f32 = direction.iter().map(|v| v * v).sum();
        if !length_squared.is_finite() || (length_squared - 1.0).abs() > 1e-4 {
            return Err(Error::InvalidConfiguration("invalid directional light"));
        }
        self.sun = direction;
        Ok(self)
    }

    /// Attach stable wind coordinates and elapsed animation time.
    #[must_use = "Use the returned view because the original wind state is unchanged"]
    pub const fn with_wind(mut self, frame: WindFrame) -> Self {
        self.wind = Some(frame);
        self
    }

    /// Left-handed forward-positive-Z perspective with depth in [0, 1].
    ///
    /// # Errors
    /// Rejects invalid FOV, aspect ratio, near and far planes.
    pub fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Result<Self> {
        if !fov_y.is_finite()
            || fov_y <= 0.0
            || fov_y >= core::f32::consts::PI
            || !aspect.is_finite()
            || aspect <= 0.0
            || !near.is_finite()
            || !far.is_finite()
            || near <= 0.0
            || far <= near
        {
            return Err(Error::InvalidConfiguration(
                "invalid tree perspective camera",
            ));
        }
        let focal = 1.0 / (fov_y * 0.5).tan();
        let depth = far / (far - near);
        Self::new(
            [
                [focal / aspect, 0.0, 0.0, 0.0],
                [0.0, focal, 0.0, 0.0],
                [0.0, 0.0, depth, 1.0],
                [0.0, 0.0, -near * depth, 0.0],
            ],
            [0.0, 0.0, 1.0],
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawUniform {
    projection: [[f32; 4]; 4],
    material: [f32; 4],
    wind_parameters: [f32; 4],
    wind_source: [f32; 4],
    field_axes: [[f32; 4]; 3],
    field_origin: [f32; 4],
    field_phase: [f32; 4],
    camera_forward: [f32; 4],
    billboard_source: [f32; 4],
    eye: [f32; 4],
    sun: [f32; 4],
}

/// Render targets and material alpha-cutoff semantics.
#[derive(Clone, Copy, Debug)]
pub struct TreeRenderConfig {
    pub color_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    /// Match the caller-owned camera projection and depth clear value.
    pub depth_compare: wgpu::CompareFunction,
    pub sample_count: u32,
    /// Mark visible tree fragments with stencil reference 1 for temporal history rejection.
    pub reactive_stencil: bool,
    /// Allocate optional single-sample raw triangle-coverage pipelines.
    pub triangle_coverage: bool,
}

#[derive(Clone, Copy)]
enum PassKind {
    Mesh,
    Module,
    Impostor,
}

/// Optional texture-driven wind on a single authored material.
pub struct MeshWind<'a> {
    pub parameters: WindParameters,
    pub map: &'a wgpu::TextureView,
    /// Unnormalized source-space bounds centre Y and radius.
    pub source_center_y: f32,
    pub source_radius: f32,
}

#[derive(Clone, Copy)]
struct MaterialWind {
    parameters: WindParameters,
    source_center_y: f32,
    source_radius: f32,
}

impl MeshWind<'_> {
    fn validate(&self) -> Result<()> {
        self.parameters.validate()?;
        if !self.source_center_y.is_finite()
            || !self.source_radius.is_finite()
            || self.source_radius <= 0.0
        {
            return Err(Error::InvalidConfiguration("invalid wind source bounds"));
        }
        self.parameters
            .max_displacement(self.source_center_y + self.source_radius)?;
        Ok(())
    }
}

/// One source material can be authored triangles or GPU-expanded modules.
/// Both use the same canonical candidate list and GPU compactor.
pub struct TreeMaterial<'a> {
    pub geometry: TreeGeometry,
    pub source_view: &'a wgpu::TextureView,
    pub alpha_cutoff: f32,
    pub wind: Option<MeshWind<'a>>,
    pub billboard: Option<Billboard>,
}

struct MeshDraw {
    geometry: TreeGeometry,
    module_bind: Option<wgpu::BindGroup>,
    bind: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    indirect: wgpu::Buffer,
    tier: usize,
    source_indirect_offset: u64,
    cutoff: f32,
    wind: Option<MaterialWind>,
    billboard: Option<Billboard>,
}

/// Every authored mesh tier shares one GPU-visible instance list across its
/// material draws, and the family emits one composite impostor draw.
pub struct TreeRenderer {
    pipelines: TreePipelines,
    mesh_draws: Vec<MeshDraw>,
    atlas_variant_ids: Option<Vec<u64>>,
    atlas_radius_scales: Vec<f32>,
    impostor_bind: wgpu::BindGroup,
    impostor_uniforms: wgpu::Buffer,
    instance_bindings: Vec<wgpu::BindGroup>,
    compactor: GpuCompactor,
    impostor_indirect_offset: u64,
}

#[derive(Clone, Copy)]
enum PassOutput {
    Color,
    Coverage,
    PrimitiveIds,
}

fn render_pipeline(
    device: &wgpu::Device,
    pipeline_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    pass_kind: PassKind,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    config: TreeRenderConfig,
    output: PassOutput,
) -> wgpu::RenderPipeline {
    let (name, vertex_entry, fragment_entry, alpha_to_coverage) = match pass_kind {
        PassKind::Mesh => (
            "i-love-proland instanced source trees",
            "mesh_vs",
            "mesh_fs",
            config.sample_count > 1,
        ),
        PassKind::Module => (
            "i-love-proland GPU-expanded tapered branches and canopy modules",
            "module_vs",
            "module_fs",
            config.sample_count > 1,
        ),
        PassKind::Impostor => (
            "i-love-proland instanced textured impostors",
            "impostor_vs",
            "impostor_fs",
            config.sample_count > 1,
        ),
    };
    let coverage = matches!(output, PassOutput::Coverage);
    let (fragment_entry, alpha_to_coverage) = match output {
        PassOutput::Color => (fragment_entry, alpha_to_coverage),
        PassOutput::Coverage => (
            match pass_kind {
                PassKind::Mesh | PassKind::Module => "mesh_coverage_fs",
                PassKind::Impostor => "impostor_coverage_fs",
            },
            false,
        ),
        PassOutput::PrimitiveIds => (
            match pass_kind {
                PassKind::Mesh => "mesh_ids_fs",
                PassKind::Module => "module_ids_fs",
                PassKind::Impostor => "impostor_ids_fs",
            },
            false,
        ),
    };
    let additive = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(name),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: vertex_buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: (!coverage).then_some(wgpu::DepthStencilState {
            format: config.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(config.depth_compare),
            stencil: if config.reactive_stencil {
                let face = wgpu::StencilFaceState {
                    pass_op: wgpu::StencilOperation::Replace,
                    ..wgpu::StencilFaceState::IGNORE
                };
                wgpu::StencilState {
                    front: face,
                    back: face,
                    read_mask: 0,
                    write_mask: 1,
                }
            } else {
                wgpu::StencilState::default()
            },
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: if coverage { 1 } else { config.sample_count },
            alpha_to_coverage_enabled: alpha_to_coverage,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: if coverage {
                    wgpu::TextureFormat::Rgba16Float
                } else {
                    config.color_format
                },
                blend: coverage.then_some(wgpu::BlendState {
                    color: additive,
                    alpha: additive,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn render_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use wgpu::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderStages};
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("i-love-proland tree render bindings"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 5,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 8,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 6,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 7,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

fn module_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("i-love-proland compact GPU module bank bindings"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

fn instance_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("i-love-proland shared tier instance layout"),
        entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    })
}

fn instance_bindings(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    compactor: &GpuCompactor,
) -> Result<Vec<wgpu::BindGroup>> {
    (0..compactor.bin_count())
        .map(|tier| {
            let bin = compactor
                .bin(tier)
                .ok_or(Error::InvalidConfiguration("missing instance bin"))?;
            Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("i-love-proland shared tier instances"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(bin.candidates),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(bin.indices),
                    },
                ],
            }))
        })
        .collect()
}

struct MaterialBindings<'a> {
    atlas: &'a AtlasTexture,
    atlas_sampler: &'a wgpu::Sampler,
    source_view: &'a wgpu::TextureView,
    source_sampler: &'a wgpu::Sampler,
    wind_view: &'a wgpu::TextureView,
}

fn make_draw_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    materials: &MaterialBindings<'_>,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("i-love-proland tree indirect draw bindings"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&materials.atlas.view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&materials.atlas.normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(materials.atlas_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(materials.source_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(materials.source_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(materials.wind_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: materials.atlas.scale_buffer.as_entire_binding(),
            },
        ],
    })
}

fn make_source_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("i-love-proland source UV repeat and linear sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 8,
        ..Default::default()
    })
}

fn new_uniform(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("i-love-proland material camera uniforms"),
        size: core::mem::size_of::<DrawUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn build_mesh_draw(
    pipelines: &TreePipelines,
    tier: (usize, &CompactedBin<'_>),
    source: TreeMaterial<'_>,
    atlas: &AtlasTexture,
) -> MeshDraw {
    let device = pipelines.device();
    let uniforms = new_uniform(device);
    let bind = make_draw_bind(
        device,
        &pipelines.material_layout,
        &uniforms,
        &MaterialBindings {
            atlas,
            atlas_sampler: &pipelines.atlas_sampler,
            source_view: source.source_view,
            source_sampler: &pipelines.source_sampler,
            wind_view: source
                .wind
                .as_ref()
                .map_or(source.source_view, |wind| wind.map),
        },
    );
    let module_bind = match &source.geometry {
        TreeGeometry::Mesh(_) => None,
        TreeGeometry::Modules(modules) => {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("i-love-proland compact module vertices and stride"),
                layout: &pipelines.module_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: modules.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: modules.uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&modules.canopy.view),
                    },
                ],
            }))
        }
    };
    let indirect = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("i-love-proland material indirect arguments"),
        contents: bytemuck::bytes_of(&IndexedDraw {
            index_count: source.geometry.index_count(),
            instance_count: 0,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        }),
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
    });
    MeshDraw {
        geometry: source.geometry,
        module_bind,
        bind,
        uniforms,
        indirect,
        tier: tier.0,
        source_indirect_offset: tier.1.indirect_offset,
        cutoff: source.alpha_cutoff,
        billboard: source.billboard,
        wind: source.wind.map(|wind| MaterialWind {
            parameters: wind.parameters,
            source_center_y: wind.source_center_y,
            source_radius: wind.source_radius,
        }),
    }
}

/// Immutable device and render-target-specific state.
///
/// Clones share the
/// actual GPU pipelines, layouts, samplers and billboard index buffer.
/// Each physical family retains its own material and instance bindings.
#[derive(Clone)]
pub struct TreePipelines {
    compaction: CompactionPipeline,
    config: TreeRenderConfig,
    triangle_ids: bool,
    normal: DrawPipelines,
    coverage: Option<DrawPipelines>,
    material_layout: wgpu::BindGroupLayout,
    instance_layout: wgpu::BindGroupLayout,
    module_layout: wgpu::BindGroupLayout,
    atlas_sampler: wgpu::Sampler,
    source_sampler: wgpu::Sampler,
    placeholder: wgpu::TextureView,
    quad_indices: wgpu::Buffer,
}

#[derive(Clone)]
struct DrawPipelines {
    mesh: wgpu::RenderPipeline,
    modules: wgpu::RenderPipeline,
    impostor: wgpu::RenderPipeline,
}

fn placeholder_texture(device: &wgpu::Device) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("i-love-proland unused impostor source texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

// The primitive-index extension belongs to the complete optional
// shader, not to the shared WGSL fragment.
fn tree_shader(device: &wgpu::Device, triangle_ids: bool) -> wgpu::ShaderModule {
    let source = if triangle_ids {
        format!(
            "enable primitive_index;\n{SHADER}\n{}",
            include_str!("triangle_ids.wgsl.inc")
        )
    } else {
        SHADER.to_owned()
    };
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("i-love-proland mesh and 32-angle impostor shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn compile_draw_pipelines(
    device: &wgpu::Device,
    config: TreeRenderConfig,
    triangle_ids: bool,
    build_coverage: bool,
    [material_layout, instance_layout, module_layout]: [&wgpu::BindGroupLayout; 3],
) -> (DrawPipelines, Option<DrawPipelines>) {
    let shader = tree_shader(device, triangle_ids);
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("i-love-proland standard tree and impostor layout"),
        bind_group_layouts: &[Some(material_layout), Some(instance_layout)],
        immediate_size: 0,
    });
    let module_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("i-love-proland source module expansion layout"),
        bind_group_layouts: &[
            Some(material_layout),
            Some(instance_layout),
            Some(module_layout),
        ],
        immediate_size: 0,
    });
    let vertex_layout = [Some(wgpu::VertexBufferLayout {
        array_stride: core::mem::size_of::<TreeVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x2],
    })];
    let make = |output| DrawPipelines {
        mesh: render_pipeline(
            device,
            &pipeline_layout,
            &shader,
            PassKind::Mesh,
            &vertex_layout,
            config,
            output,
        ),
        modules: render_pipeline(
            device,
            &module_pipeline_layout,
            &shader,
            PassKind::Module,
            &[],
            config,
            output,
        ),
        impostor: render_pipeline(
            device,
            &pipeline_layout,
            &shader,
            PassKind::Impostor,
            &[],
            config,
            output,
        ),
    };
    let normal = make(if triangle_ids {
        PassOutput::PrimitiveIds
    } else {
        PassOutput::Color
    });
    let coverage = build_coverage.then(|| make(PassOutput::Coverage));
    (normal, coverage)
}

impl TreePipelines {
    /// Compile once for every compatible render-target configuration.
    ///
    /// # Errors
    /// Rejects an invalid multisample count.
    pub fn new(compaction: &CompactionPipeline, config: TreeRenderConfig) -> Result<Self> {
        Self::compile(compaction, config, false)
    }

    /// Build a diagnostic pipeline that writes primitive IDs instead of color.
    /// Requires the `wgpu::Features::PRIMITIVE_INDEX` feature and a single-sample target.
    ///
    /// # Errors
    /// Rejects unsupported sample settings or a device without the feature.
    pub fn new_triangle_ids(
        compaction: &CompactionPipeline,
        config: TreeRenderConfig,
    ) -> Result<Self> {
        if config.sample_count != 1
            || !compaction
                .device()
                .features()
                .contains(wgpu::Features::PRIMITIVE_INDEX)
        {
            return Err(Error::InvalidConfiguration(
                "triangle identity capture requires one sample and PRIMITIVE_INDEX",
            ));
        }
        Self::compile(compaction, config, true)
    }

    fn compile(
        compaction: &CompactionPipeline,
        config: TreeRenderConfig,
        triangle_ids: bool,
    ) -> Result<Self> {
        if config.sample_count == 0 || !config.sample_count.is_power_of_two() {
            return Err(Error::InvalidConfiguration("invalid tree sample count"));
        }
        if config.reactive_stencil && !config.depth_format.has_stencil_aspect() {
            return Err(Error::InvalidConfiguration(
                "reactive tree rendering requires a stencil aspect",
            ));
        }
        let device = compaction.device();
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("i-love-proland angular view trilinear sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let source_sampler = make_source_sampler(device);
        let material_layout = render_layout(device);
        let instance_layout = instance_layout(device);
        let module_layout = module_layout(device);
        let (normal, coverage) = compile_draw_pipelines(
            device,
            config,
            triangle_ids,
            config.triangle_coverage,
            [&material_layout, &instance_layout, &module_layout],
        );
        let quad_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("i-love-proland billboard quad 6 indices"),
            contents: bytemuck::cast_slice(&[0_u32, 1, 2, 2, 1, 3]),
            usage: wgpu::BufferUsages::INDEX,
        });
        let placeholder = placeholder_texture(device);
        Ok(Self {
            compaction: compaction.clone(),
            config,
            triangle_ids,
            normal,
            coverage,
            material_layout,
            instance_layout,
            module_layout,
            atlas_sampler,
            source_sampler,
            placeholder,
            quad_indices,
        })
    }

    /// Recompile only target-dependent color pipelines, retaining every
    /// existing bind layout, sampler, compaction pipeline and coverage pass.
    ///
    /// # Errors
    /// Rejects invalid sample counts and multisampled primitive-ID capture.
    pub fn with_sample_count(&self, sample_count: u32) -> Result<Self> {
        if !matches!(sample_count, 1 | 2 | 4 | 8 | 16) || (self.triangle_ids && sample_count != 1) {
            return Err(Error::InvalidConfiguration("invalid tree sample count"));
        }
        let mut next = self.clone();
        if sample_count != self.config.sample_count {
            next.config.sample_count = sample_count;
            let (normal, _) = compile_draw_pipelines(
                self.device(),
                next.config,
                self.triangle_ids,
                false,
                [
                    &self.material_layout,
                    &self.instance_layout,
                    &self.module_layout,
                ],
            );
            next.normal = normal;
        }
        Ok(next)
    }

    #[must_use = "Use the owning device to create compatible render resources"]
    pub const fn device(&self) -> &wgpu::Device {
        self.compaction.device()
    }
}

fn validate_material_tiers(
    compactor: &GpuCompactor,
    sources: &[Vec<TreeMaterial<'_>>],
) -> Result<()> {
    if sources.len() != compactor.mesh_lods().tiers().len()
        || sources.iter().any(|tier| {
            tier.is_empty()
                || tier
                    .iter()
                    .any(|s| !s.alpha_cutoff.is_finite() || !(0.0..=1.0).contains(&s.alpha_cutoff))
        })
    {
        return Err(Error::InvalidConfiguration("invalid forest material tiers"));
    }
    for source in sources.iter().flatten() {
        if let Some(wind) = &source.wind {
            wind.validate()?;
        }
    }
    for (tier, source) in sources.iter().enumerate() {
        if compactor
            .bin(tier)
            .is_none_or(|bin| bin.index_count != source[0].geometry.index_count())
        {
            return Err(Error::InvalidConfiguration(
                "incompatible mesh LOD draw indexes",
            ));
        }
    }
    if compactor
        .bin(compactor.mesh_lods().impostor_bin())
        .is_none_or(|bin| bin.index_count != 6)
    {
        return Err(Error::InvalidConfiguration(
            "incompatible impostor draw indexes",
        ));
    }
    Ok(())
}

impl TreeRenderer {
    /// Whether a pipeline bundle can draw this family's retained resources.
    #[must_use = "Validate all retained families before changing their pipelines"]
    pub fn compatible_pipelines(&self, pipelines: &TreePipelines) -> bool {
        pipelines.material_layout == self.pipelines.material_layout
            && pipelines.instance_layout == self.pipelines.instance_layout
            && pipelines.module_layout == self.pipelines.module_layout
    }

    /// Install a sample-count variant of the original shared pipeline bundle.
    /// No source geometry, textures, materials, instances or indirect buffers
    /// are rebuilt.
    ///
    /// # Errors
    /// Rejects a bundle that does not share the original binding layouts.
    pub fn set_pipelines(&mut self, pipelines: &TreePipelines) -> Result<()> {
        if !self.compatible_pipelines(pipelines) {
            return Err(Error::InvalidConfiguration(
                "incompatible retained tree pipeline layouts",
            ));
        }
        self.pipelines = pipelines.clone();
        Ok(())
    }

    /// Bind a physical family to a shared immutable pipeline bundle.
    /// All materials within a tier share that tier's compacted instances.
    ///
    /// # Errors
    /// Rejects invalid materials, capacity or incompatible tier indexes.
    pub fn new(
        pipelines: &TreePipelines,
        capacity: u32,
        lods: MeshLods,
        sources: Vec<Vec<TreeMaterial<'_>>>,
        atlas: &AtlasTexture,
    ) -> Result<Self> {
        let device = pipelines.device();
        let compactor = GpuCompactor::new(&pipelines.compaction, capacity, lods, 6)?;
        validate_material_tiers(&compactor, &sources)?;
        let mut module_variant_ids: Option<Vec<u64>> = None;
        for source in sources.iter().flatten() {
            if let TreeGeometry::Modules(modules) = &source.geometry {
                match &module_variant_ids {
                    Some(ids) if ids != modules.variant_ids() => {
                        return Err(Error::InvalidConfiguration(
                            "all module tiers must use the same source variant catalog",
                        ));
                    }
                    Some(_) => {}
                    None => module_variant_ids = Some(modules.variant_ids().to_vec()),
                }
            }
        }
        if module_variant_ids
            .as_deref()
            .is_some_and(|catalog| atlas.variant_ids.as_deref() != Some(catalog))
        {
            return Err(Error::InvalidConfiguration(
                "module geometry requires per-form angular atlases in canonical slot order",
            ));
        }
        let impostor_bin = compactor
            .bin(compactor.mesh_lods().impostor_bin())
            .ok_or(Error::InvalidConfiguration("missing impostor bin"))?;
        let instance_bindings = instance_bindings(device, &pipelines.instance_layout, &compactor)?;
        let mut mesh_draws = Vec::new();
        for (tier, materials) in sources.into_iter().enumerate() {
            let bin = compactor
                .bin(tier)
                .ok_or(Error::InvalidConfiguration("missing mesh LOD bin"))?;
            mesh_draws.extend(
                materials
                    .into_iter()
                    .map(|source| build_mesh_draw(pipelines, (tier, &bin), source, atlas)),
            );
        }
        let impostor_uniforms = new_uniform(device);
        let impostor_bind = make_draw_bind(
            device,
            &pipelines.material_layout,
            &impostor_uniforms,
            &MaterialBindings {
                atlas,
                atlas_sampler: &pipelines.atlas_sampler,
                source_view: &pipelines.placeholder,
                source_sampler: &pipelines.source_sampler,
                wind_view: &pipelines.placeholder,
            },
        );
        Ok(Self {
            pipelines: pipelines.clone(),
            mesh_draws,
            atlas_variant_ids: atlas.variant_ids.clone(),
            atlas_radius_scales: atlas.radius_scales.clone(),
            impostor_bind,
            impostor_uniforms,
            instance_bindings,
            impostor_indirect_offset: impostor_bin.indirect_offset,
            compactor,
        })
    }

    /// The shared immutable state; other compatible families can use it.
    #[must_use = "Use the initialized pipelines when drawing trees"]
    pub const fn pipelines(&self) -> &TreePipelines {
        &self.pipelines
    }

    /// Read-only access to classification metadata and compacted bins.
    #[must_use = "Use the compactor to update visibility and LOD bins"]
    pub const fn compactor(&self) -> &GpuCompactor {
        &self.compactor
    }

    /// Require the render-local dense slot to point at the same canonical
    /// source variant as the persistent GPU metadata; never silently render
    /// a different species when a source variant is missing from the bank.
    fn validate_render_models<'a>(
        &self,
        candidates: impl IntoIterator<Item = &'a PackedInstance>,
    ) -> Result<()> {
        for object in candidates {
            let index =
                usize::try_from(object.render_model[0]).map_err(|_| Error::IndexOverflow)?;
            if self
                .atlas_variant_ids
                .as_ref()
                .is_some_and(|ids| ids.get(index).is_none_or(|&id| id != object.variant_id()))
            {
                return Err(Error::InvalidConfiguration(
                    "impostor visual model does not match canonical source variant",
                ));
            }
            let scale = *self
                .atlas_radius_scales
                .get(index)
                .ok_or(Error::InvalidConfiguration(
                    "missing impostor visual model scale",
                ))?;
            let required = object.axis_radii[..3]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max)
                * scale;
            let physical = object.position_radius[3];
            if !required.is_finite()
                || required <= 0.0
                || !physical.is_finite()
                || physical <= 0.0
                || required > physical * 8.0_f32.mul_add(f32::EPSILON, 1.0)
            {
                return Err(Error::InvalidConfiguration(
                    "impostor exceeds physical culling radius",
                ));
            }
        }
        Ok(())
    }

    /// Replace the resident candidate batch, growing only capacity-dependent
    /// instance storage and bindings when necessary.
    ///
    /// # Errors
    /// Rejects candidate batches beyond the device limits.
    pub fn set_candidates(
        &mut self,
        queue: &wgpu::Queue,
        candidates: &[PackedInstance],
    ) -> Result<bool> {
        self.validate_render_models(candidates.iter())?;
        if self.compactor.set_candidates(queue, candidates)? {
            self.instance_bindings = instance_bindings(
                self.pipelines.device(),
                &self.pipelines.instance_layout,
                &self.compactor,
            )?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Patch changed dense resident slots without reallocating any render
    /// binding. Submit this encoder before preparing another frame.
    ///
    /// # Errors
    /// Rejects invalid sparse updates or counts beyond current capacity.
    pub fn patch_candidates(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        count: u32,
        patches: &[CandidatePatch],
    ) -> Result<()> {
        self.validate_render_models(patches.iter().map(CandidatePatch::candidate))?;
        self.compactor
            .patch_candidates(queue, encoder, count, patches)
    }

    /// Upload one camera matrix, keeping original alpha cutoffs per material.
    pub fn set_camera(&self, queue: &wgpu::Queue, camera: TreeCamera) {
        let mut uniform = DrawUniform {
            projection: camera.projection,
            material: [
                0.0,
                f32::from(u8::from(self.pipelines.config.sample_count > 1)),
                0.0,
                0.0,
            ],
            wind_parameters: [0.0; 4],
            wind_source: [0.0; 4],
            field_axes: [[0.0; 4]; 3],
            field_origin: [0.0; 4],
            field_phase: [0.0; 4],
            camera_forward: [camera.forward[0], camera.forward[1], camera.forward[2], 0.0],
            billboard_source: [0.0; 4],
            eye: [camera.eye[0], camera.eye[1], camera.eye[2], 0.0],
            sun: [camera.sun[0], camera.sun[1], camera.sun[2], 0.0],
        };
        for (material_id, material) in self.mesh_draws.iter().enumerate() {
            uniform.material[0] = material.cutoff;
            // Diagnostic-only immutable draw identity, not used by production shading.
            #[expect(
                clippy::cast_precision_loss,
                reason = "one material draw ordinal per GPU binding, always much smaller than 2^24"
            )]
            let draw_id = material_id as f32;
            uniform.material[2] = draw_id;
            uniform.billboard_source = material.billboard.map_or([0.0; 4], |b| {
                let [x, y, z] = b.center();
                [x, y, z, b.radius()]
            });
            uniform.wind_parameters = [0.0; 4];
            if let (Some(wind), Some(frame)) = (material.wind, camera.wind) {
                let p = wind.parameters;
                uniform.wind_parameters = [
                    p.spatial_scale,
                    p.height_start,
                    p.height_exponent,
                    p.intensity,
                ];
                uniform.wind_source = [wind.source_center_y, wind.source_radius, 0.0, 0.0];
                (
                    uniform.field_axes,
                    uniform.field_origin,
                    uniform.field_phase,
                ) = frame.uniforms(p);
            }
            queue.write_buffer(&material.uniforms, 0, bytemuck::bytes_of(&uniform));
        }
        uniform.material[0] = 0.0;
        uniform.material[2] = -1.0; // composite impostor is a different primitive namespace
        uniform.wind_parameters = [0.0; 4];
        queue.write_buffer(&self.impostor_uniforms, 0, bytemuck::bytes_of(&uniform));
    }

    /// Classify resident candidates, then copy each GPU-computed tier
    /// count into its material indirect arguments in the same encoder.
    ///
    /// # Errors
    /// Rejects a GPU LOD layout that cannot fit the shader uniform ABI.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: GpuView,
    ) -> Result<()> {
        self.compactor.encode(queue, encoder, view)?;
        for material in &self.mesh_draws {
            encoder.copy_buffer_to_buffer(
                self.compactor.indirect(),
                material.source_indirect_offset + 4,
                &material.indirect,
                4,
                4,
            );
        }
        Ok(())
    }

    /// Draw every mesh tier's materials with its compacted instance set,
    /// then emit precisely one composite middle-distance impostor draw.
    pub fn draw<'pass>(&'pass self, pass: &mut wgpu::RenderPass<'pass>) {
        self.draw_using(pass, &self.pipelines.normal);
    }

    /// Count rasterized triangle coverage in a single-sample `RGBA16Float`
    /// additive pass cleared to zero, with no depth or alpha rejection.
    /// Red counts mesh/module coverage; green counts impostor coverage.
    /// Integer half-float counts are exact up to 2048.
    ///
    /// # Errors
    /// Requires triangle coverage pipelines to have been requested at creation.
    pub fn draw_triangle_coverage<'pass>(
        &'pass self,
        pass: &mut wgpu::RenderPass<'pass>,
    ) -> Result<()> {
        let pipelines = self
            .pipelines
            .coverage
            .as_ref()
            .ok_or(Error::InvalidConfiguration(
                "triangle coverage pipelines not configured",
            ))?;
        self.draw_using(pass, pipelines);
        Ok(())
    }

    fn draw_using<'pass>(
        &'pass self,
        pass: &mut wgpu::RenderPass<'pass>,
        pipelines: &'pass DrawPipelines,
    ) {
        for material in &self.mesh_draws {
            pass.set_bind_group(0, &material.bind, &[]);
            pass.set_bind_group(1, &self.instance_bindings[material.tier], &[]);
            match &material.geometry {
                TreeGeometry::Mesh(mesh) => {
                    pass.set_pipeline(&pipelines.mesh);
                    pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                    pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                }
                TreeGeometry::Modules(modules) => {
                    pass.set_pipeline(&pipelines.modules);
                    if let Some(bind) = &material.module_bind {
                        pass.set_bind_group(2, bind, &[]);
                    }
                    pass.set_index_buffer(modules.index.slice(..), wgpu::IndexFormat::Uint32);
                }
            }
            pass.draw_indexed_indirect(&material.indirect, 0);
        }
        pass.set_pipeline(&pipelines.impostor);
        pass.set_bind_group(0, &self.impostor_bind, &[]);
        pass.set_bind_group(
            1,
            &self.instance_bindings[self.instance_bindings.len() - 1],
            &[],
        );
        pass.set_index_buffer(
            self.pipelines.quad_indices.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        pass.draw_indexed_indirect(self.compactor.indirect(), self.impostor_indirect_offset);
    }

    #[must_use = "Use the count to enumerate the available material draws"]
    pub const fn material_count(&self) -> usize {
        self.mesh_draws.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impostor_shader_validates_without_an_adapter() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = wgsl::parse_str(SHADER)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(SHADER)));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(SHADER)));
    }

    #[test]
    fn primitive_identity_shader_parses_and_validates_with_production_entries() {
        let source = format!(
            "enable primitive_index;\n{SHADER}\n{}",
            include_str!("triangle_ids.wgsl.inc")
        );
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .expect("primitive-ID shader WGSL must parse");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("production and primitive-ID shader entries must validate");
    }

    #[test]
    fn atlas_size_validation() {
        let len = 8 * 4 * 16 * 16 * 4;
        let image = AtlasImage::new(16, 2, vec![0; len], vec![0; len]).unwrap();
        assert_eq!((image.width(), image.height()), (128, 64));
        assert_eq!(image.rgba().len(), len);
        assert!(AtlasImage::new(4, 1, vec![], vec![]).is_err());
        assert!(AtlasImage::new(16, 4, vec![], vec![]).is_err());
        assert!(AtlasImage::new(16, 2, vec![], vec![]).is_err());
    }

    #[test]
    fn isolated_mips_preserve_odd_sized_view_coverage_and_color() {
        let tile = 13_u32;
        let gutter = 2_u32;
        let side = tile - 2 * gutter;
        let width = tile * AZIMUTH_VIEWS;
        let mut rgba = vec![255; (width * tile * ELEVATION_VIEWS * 4) as usize];
        // Deliberately unrelated opaque white gutters and transparent
        // saturated magenta content must not leak into neighbouring views.
        for e in 0..ELEVATION_VIEWS {
            for a in 0..AZIMUTH_VIEWS {
                for y in 0..side {
                    for x in 0..side {
                        let i = (4 * ((e * tile + gutter + y) * width + a * tile + gutter + x))
                            as usize;
                        let visible = x == y;
                        rgba[i..i + 4].copy_from_slice(if !visible {
                            &[255, 0, 255, 0]
                        } else if a == 0 && e == 0 {
                            &[255, 0, 0, 255]
                        } else {
                            &[0, 255, 0, 255]
                        });
                    }
                }
            }
        }
        let normals = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [128, 255, 128, p[3]])
            .collect();
        let atlas = AtlasImage::new(tile, gutter, rgba, normals).unwrap();
        let (levels, bytes) = atlas.isolated_mips(atlas.rgba(), true);
        let (normal_levels, normal_bytes) = atlas.isolated_mips(atlas.normals_rgba(), false);
        assert_eq!(levels, normal_levels);
        for (color, normal) in bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(normal_bytes.as_chunks::<4>().0)
        {
            assert_eq!(color[3], normal[3]);
            assert_eq!(normal[1], normal[3]);
            assert!((i16::from(normal[0]) * 2 - i16::from(normal[3])).abs() <= 2);
        }
        assert_eq!(levels, 4);
        let layer_bytes: usize = (0..levels).map(|l| ((side >> l).pow(2) * 4) as usize).sum();
        assert_eq!(bytes.len(), layer_bytes * 32);
        for (view, layer) in bytes.chunks_exact(layer_bytes).enumerate() {
            let mut offset = 0;
            for level in 0..levels {
                let pixel_count = (side >> level).pow(2) as usize;
                let pixels = &layer[offset..offset + pixel_count * 4];
                let mut mean = 0.0;
                for pixel in pixels.as_chunks::<4>().0 {
                    let alpha = f64::from(pixel[3]) / 255.0;
                    mean += alpha;
                    let channel = if view == 0 { pixel[0] } else { pixel[1] };
                    let other = if view == 0 { pixel[1] } else { pixel[0] };
                    assert_eq!((other, pixel[2]), (0, 0));
                    assert!((f64::from(srgb_to_linear(channel)) - alpha).abs() < 0.007);
                }
                mean /= f64::from((side >> level).pow(2));
                assert!((mean - 1.0 / f64::from(side)).abs() <= 0.5 / 255.0 + 1e-9);
                offset += pixel_count * 4;
            }
        }
    }

    #[test]
    fn perspective_validation() {
        assert!(
            TreeCamera::perspective(core::f32::consts::FRAC_PI_2, 16.0 / 9.0, 0.5, 50_000.0,)
                .is_ok()
        );
        assert!(TreeCamera::perspective(0.0, 1.0, 0.1, 100.0).is_err());
        assert!(TreeCamera::perspective(core::f32::consts::FRAC_PI_2, 1.0, 0.1, 0.1,).is_err());
        assert!(TreeCamera::new([[f32::NAN; 4]; 4], [0., 0., 1.]).is_err());
    }
}
