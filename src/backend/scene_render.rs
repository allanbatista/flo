//! Extract Bevy scene → Flo Vulkan/OpenGL.
//!
//! Parity targets (Bevy StandardMaterial forward path):
//! visibility, active camera + ClearColor + Exposure, multi-light
//! (directional/point/spot, MAX_LIGHTS), alpha modes (Opaque/Mask/Blend with
//! back-to-front sort), emissive (factor + texture), cull/double-sided,
//! CPU skinning, FloSurface/FloDynamicMesh markers.
//!
//! Performance: static meshes are GPU-cached and drawn **instanced**, grouped
//! by (mesh, material); per-frame data lives in one UBO (no per-draw light
//! uploads).

use bevy::asset::AssetId;
use bevy::camera::{Camera, Camera3d, ClearColor, ClearColorConfig, Exposure, Projection};
use bytemuck::Zeroable;
use bevy::light::{
    CascadeShadowConfig, DirectionalLight, GlobalAmbientLight, NotShadowCaster,
    NotShadowReceiver, PointLight, SpotLight,
};
use bevy::math::{Mat3, Mat4, Vec3, Vec4};
use bevy::mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy::mesh::{Mesh3d, PrimitiveTopology};
use bevy::pbr::{MeshMaterial3d, StandardMaterial};
use bevy::prelude::*;
use bevy::render::render_resource::Face;
use bevy::window::{PrimaryWindow, RawHandleWrapperHolder};
use std::collections::HashMap;

use crate::scene::mesh::{MeshData, Vertex};
use crate::scene::texture_data::{GpuImage, TextureData};

use super::flo_components::{FloDynamicMesh, FloSurface};
use super::{resolve_backend, BackendKind, BackendPreference, RenderEngine};

// Scene shaders embedded at compile time — host apps ship no shader files.
#[cfg(feature = "vulkan")]
const SCENE_VERT_SPV: &[u8] = include_bytes!("../../shaders/scene.vert.spv");
#[cfg(feature = "vulkan")]
const SCENE_FRAG_SPV: &[u8] = include_bytes!("../../shaders/scene.frag.spv");
#[cfg(feature = "vulkan")]
const SHADOW_VERT_SPV: &[u8] = include_bytes!("../../shaders/shadow.vert.spv");
#[cfg(feature = "vulkan")]
const SHADOW_FRAG_SPV: &[u8] = include_bytes!("../../shaders/shadow.frag.spv");
#[cfg(feature = "opengl")]
const GL_SHADOW_VERT: &str = include_str!("../../shaders/opengl/shadow.vert");
#[cfg(feature = "opengl")]
const GL_SCENE_VERT: &str = include_str!("../../shaders/opengl/scene.vert");
#[cfg(feature = "opengl")]
const GL_SCENE_FRAG: &str = include_str!("../../shaders/opengl/scene.frag");

pub const MAX_LIGHTS: usize = 16;
pub const SHADOW_MAP_SIZE: u32 = 2048;

// ---------------------------------------------------------------------------
// Frame data (matches shaders/common/scene_frame.glsl, std140)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLight {
    /// xyz world position (point/spot), w = 1/range²
    pub pos_range: [f32; 4],
    /// dir: xyz = direction TO light; spot: xyz = axis light→scene; w = type (0/1/2)
    pub dir_type: [f32; 4],
    /// rgb premultiplied radiance, w = casts shadow
    pub color_shadow: [f32; 4],
    /// x = cos(outer), y = 1/(cos(inner)-cos(outer))
    pub cone: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameData {
    pub view_proj: [[f32; 4]; 4],
    pub light_space: [[f32; 4]; 4],
    /// Directional CSM far cascade (near cascade is `light_space`).
    pub light_space_far: [[f32; 4]; 4],
    pub spot_light_space: [[f32; 4]; 4],
    /// xyz camera position, w = light count
    pub view_pos: [f32; 4],
    /// rgb ambient radiance, w = exposure
    pub ambient_exposure: [f32; 4],
    /// x = shadow enabled, y = texel size, z = depth bias, w = normal bias
    pub shadow_params: [f32; 4],
    pub spot_shadow_params: [f32; 4],
    /// rgb linear, w = mode (0 off, 1 linear, 2 exp, 3 exp2, 4 atmospheric)
    pub fog_color: [f32; 4],
    pub fog_params: [f32; 4],
    pub fog_inscatter: [f32; 4],
    pub fog_dir_color: [f32; 4],
    /// x = tonemap mode, y = LUT dims (48/32/64)
    pub tonemap: [f32; 4],
    /// x = CSM split (view distance near→far), y = cascade count
    pub csm: [f32; 4],
    /// Point-light cube shadow: xyz = light position, w = 1/range
    pub point_shadow_pos: [f32; 4],
    /// x = enabled, y = texel size, z = depth bias, w = normal bias
    pub point_shadow_params: [f32; 4],
    /// 6 cube-face light matrices (+X,-X,+Y,-Y,+Z,-Z) in a 6-wide atlas.
    pub point_light_space: [[[f32; 4]; 4]; 6],
    pub lights: [GpuLight; MAX_LIGHTS],
}

/// Per-draw material push constants / uniforms (matches scene.frag).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialPush {
    albedo: [f32; 4],
    /// rgb emissive, w = alpha cutoff
    emissive: [f32; 4],
    /// roughness, metallic, unlit, reflectance
    rmur: [f32; 4],
    /// x = tex flags (1 mr, 2 normal, 4 ao, 8 emissive), y = alpha mode, z = double_sided
    flags_mode: [f32; 4],
    /// Affine2 UV transform matrix (x_axis.xy, y_axis.xy)
    uv_xform: [f32; 4],
    /// x,y = UV translation; z = emissive exposure weight
    uv_extra: [f32; 4],
}

impl MaterialPush {
    fn new(mat: &ResolvedMat) -> Self {
        let flags = (mat.mr_id.is_some() as u32)
            | ((mat.normal_id.is_some() as u32) << 1)
            | ((mat.ao_id.is_some() as u32) << 2)
            | ((mat.emissive_id.is_some() as u32) << 3);
        let cutoff = match mat.alpha {
            AlphaKind::Mask(c) => c,
            _ => 0.0,
        };
        let mode = mat.alpha.shader_mode();
        Self {
            albedo: mat.albedo,
            emissive: [mat.emissive[0], mat.emissive[1], mat.emissive[2], cutoff],
            rmur: [
                mat.roughness,
                mat.metallic,
                if mat.unlit { 1.0 } else { 0.0 },
                mat.reflectance,
            ],
            flags_mode: [
                flags as f32,
                mode,
                if mat.double_sided { 1.0 } else { 0.0 },
                if mat.receive_shadows { 1.0 } else { 0.0 },
            ],
            uv_xform: mat.uv_xform,
            uv_extra: [mat.uv_offset[0], mat.uv_offset[1], mat.emissive_weight, 0.0],
        }
    }
}

// ---------------------------------------------------------------------------
// Extracted frame
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawTopology {
    Triangles,
    Lines,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlphaKind {
    Opaque,
    Mask(f32),
    Blend,
    Premultiplied,
    Add,
    Multiply,
}

impl AlphaKind {
    /// Transparent modes: sorted back-to-front, depth write off.
    fn is_transparent(&self) -> bool {
        !matches!(self, AlphaKind::Opaque | AlphaKind::Mask(_))
    }

    /// Blend-state class: 0 opaque, 1 alpha, 2 premultiplied/additive, 3 multiply.
    fn blend_class(&self) -> usize {
        match self {
            AlphaKind::Opaque | AlphaKind::Mask(_) => 0,
            AlphaKind::Blend => 1,
            AlphaKind::Premultiplied | AlphaKind::Add => 2,
            AlphaKind::Multiply => 3,
        }
    }

    /// Shader alpha-mode constant (scene.frag).
    fn shader_mode(&self) -> f32 {
        match self {
            AlphaKind::Opaque => 0.0,
            AlphaKind::Mask(_) => 1.0,
            AlphaKind::Blend => 2.0,
            AlphaKind::Premultiplied => 3.0,
            AlphaKind::Add => 4.0,
            AlphaKind::Multiply => 5.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct ResolvedMat {
    pub albedo: [f32; 4],
    pub emissive: [f32; 3],
    /// 0 = emissive display-referred (Bevy default); 1 = scaled by exposure.
    pub emissive_weight: f32,
    /// Affine2 UV transform: [x_axis.xy, y_axis.xy] + translation.
    pub uv_xform: [f32; 4],
    pub uv_offset: [f32; 2],
    pub alpha: AlphaKind,
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    pub unlit: bool,
    pub double_sided: bool,
    pub cull_back: bool,
    pub base_id: Option<AssetId<Image>>,
    pub mr_id: Option<AssetId<Image>>,
    pub normal_id: Option<AssetId<Image>>,
    pub ao_id: Option<AssetId<Image>>,
    pub emissive_id: Option<AssetId<Image>>,
    /// Entity-level: NotShadowCaster / NotShadowReceiver.
    pub cast_shadows: bool,
    pub receive_shadows: bool,
}

pub enum GroupSource {
    /// Instanced draw of a GPU-cached mesh. `visible[i]` = instance i is in the
    /// camera frustum (drawn in the main pass); shadow passes draw all of them.
    Static {
        mesh: AssetId<Mesh>,
        models: Vec<Mat4>,
        visible: Vec<bool>,
    },
    /// CPU-built world-space geometry (skinned / FloDynamicMesh), model = I.
    Dynamic { vertices: Vec<Vertex>, indices: Vec<u32> },
}

pub struct DrawGroup {
    pub topology: DrawTopology,
    pub mat: ResolvedMat,
    pub source: GroupSource,
}

pub struct ExtractedFrame {
    pub frame: FrameData,
    pub clear_color: [f32; 4],
    /// Physical window size this frame (drives swapchain/viewport resize).
    pub viewport: (u32, u32),
    /// Window present mode requests vsync (Fifo/AutoVsync) vs uncapped.
    pub vsync: bool,
    /// Run the directional shadow pass this frame.
    pub has_shadow: bool,
    /// Run the spot shadow pass this frame.
    pub has_spot_shadow: bool,
    /// Run the point-light cube shadow pass this frame.
    pub has_point_shadow: bool,
    /// Opaque/mask groups first (instanced), then blend back-to-front.
    pub groups: Vec<DrawGroup>,
    /// bevy_egui output converted for the legacy painters.
    pub egui: Option<super::egui_bridge::EguiPaint>,
    /// Tonemapping LUT to bind this frame (None → dummy 1³).
    pub active_lut: Option<AssetId<Image>>,
}

/// Hash key for instancing: same mesh + same material + same pipeline state.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GroupKey {
    mesh: AssetId<Mesh>,
    topology: DrawTopology,
    albedo: [u32; 4],
    emissive: [u32; 3],
    alpha: (u8, u32),
    rmur: [u32; 3],
    /// unlit | double_sided<<1 | cull_back<<2
    bits: u8,
    tex: [Option<AssetId<Image>>; 5],
    uv: [u32; 6],
    emissive_weight: u32,
}

impl GroupKey {
    fn new(mesh: AssetId<Mesh>, topology: DrawTopology, m: &ResolvedMat) -> Self {
        let alpha = match m.alpha {
            AlphaKind::Opaque => (0u8, 0u32),
            AlphaKind::Mask(c) => (1, c.to_bits()),
            AlphaKind::Blend => (2, 0),
            AlphaKind::Premultiplied => (3, 0),
            AlphaKind::Add => (4, 0),
            AlphaKind::Multiply => (5, 0),
        };
        Self {
            mesh,
            topology,
            albedo: m.albedo.map(f32::to_bits),
            emissive: m.emissive.map(f32::to_bits),
            alpha,
            rmur: [
                m.roughness.to_bits(),
                m.metallic.to_bits(),
                m.reflectance.to_bits(),
            ],
            bits: (m.unlit as u8)
                | ((m.double_sided as u8) << 1)
                | ((m.cull_back as u8) << 2)
                | ((m.cast_shadows as u8) << 3)
                | ((m.receive_shadows as u8) << 4),
            tex: [m.base_id, m.mr_id, m.normal_id, m.ao_id, m.emissive_id],
            uv: [
                m.uv_xform[0].to_bits(),
                m.uv_xform[1].to_bits(),
                m.uv_xform[2].to_bits(),
                m.uv_xform[3].to_bits(),
                m.uv_offset[0].to_bits(),
                m.uv_offset[1].to_bits(),
            ],
            emissive_weight: m.emissive_weight.to_bits(),
        }
    }
}

fn bevy_exposure_blender() -> f32 {
    (-9.7_f32).exp2() / 1.2
}

// ---------------------------------------------------------------------------
// Renderer shell
// ---------------------------------------------------------------------------

pub struct FloSceneRenderer {
    backend: SceneGpu,
    /// Static mesh cache (skipped for FloDynamicMesh / skinned).
    mesh_cache: HashMap<AssetId<Mesh>, MeshData>,
    /// Categories already reported (unsupported-feature warnings fire once).
    warned: std::collections::HashSet<&'static str>,
}

impl FloSceneRenderer {
    fn warn_once(&mut self, key: &'static str, msg: impl FnOnce() -> String) {
        if self.warned.insert(key) {
            warn!("flo: {}", msg());
        }
    }
}

enum SceneGpu {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanScene),
    #[cfg(feature = "opengl")]
    OpenGl(OpenGlScene),
}

impl FloSceneRenderer {
    pub fn new(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
        msaa_samples: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        // Backends implement 1x and 4x; clamp Bevy's Sample2/Sample8.
        let samples = if msaa_samples > 1 { 4 } else { 1 };
        println!("flo: engine=flo backend={kind} msaa={samples}x");
        let backend = match kind {
            BackendKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    SceneGpu::Vulkan(VulkanScene::new(window_handle, width, height, samples)?)
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = (window_handle, width, height);
                    return Err("Vulkan feature disabled".into());
                }
            }
            BackendKind::OpenGl => {
                #[cfg(feature = "opengl")]
                {
                    SceneGpu::OpenGl(OpenGlScene::new(window_handle, width, height, samples)?)
                }
                #[cfg(not(feature = "opengl"))]
                {
                    let _ = (window_handle, width, height);
                    return Err("OpenGL feature disabled".into());
                }
            }
        };
        Ok(Self {
            backend,
            mesh_cache: HashMap::new(),
            warned: std::collections::HashSet::new(),
        })
    }

    fn render_extracted(&mut self, frame: &ExtractedFrame) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu) => gpu.draw(frame, &self.mesh_cache),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.draw(frame, &self.mesh_cache),
        }
    }

    fn ensure_image(&mut self, id: AssetId<Image>, images: &Assets<Image>, srgb: bool) {
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu) => gpu.ensure_image(id, images, srgb),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.ensure_image(id, images, srgb),
        }
    }

    /// Drop cached GPU copies of modified/removed assets so they re-upload.
    fn invalidate(&mut self, images: &[AssetId<Image>], meshes: &[AssetId<Mesh>]) {
        for m in meshes {
            self.mesh_cache.remove(m);
        }
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu) => gpu.invalidate(images, meshes),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu) => gpu.invalidate(images, meshes),
        }
    }

    /// Upload a tonemapping LUT (3D) once. Returns its cube dimension.
    fn ensure_lut(&mut self, id: AssetId<Image>, images: &Assets<Image>) -> Option<u32> {
        let img = images.get(id)?;
        let sz = img.texture_descriptor.size;
        let dims = (sz.width, sz.height, sz.depth_or_array_layers);
        // LUTs are linear (Rgb9e5 / Rgba8Unorm), never sRGB-reinterpreted.
        let fmt = map_tex_format(img.texture_descriptor.format, false)?;
        let bytes = img.data.as_ref()?;
        // Expect the full 3D volume.
        if bytes.len() < fmt.level_bytes(dims.0, dims.1) * dims.2 as usize {
            return None;
        }
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(gpu_be) => gpu_be.ensure_lut(id, bytes, dims, fmt),
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(gpu_be) => gpu_be.ensure_lut(id, bytes, dims, fmt),
        }
        Some(dims.0)
    }

    fn ensure_material_images(&mut self, mat: &ResolvedMat, images: &Assets<Image>) {
        // (id, srgb) — base/emissive are color data, the rest linear.
        let wanted = [
            (mat.base_id, true),
            (mat.mr_id, false),
            (mat.normal_id, false),
            (mat.ao_id, false),
            (mat.emissive_id, true),
        ];
        for (id, srgb) in wanted {
            if let Some(id) = id {
                self.ensure_image(id, images, srgb);
            }
        }
    }

    fn is_vulkan(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            SceneGpu::Vulkan(_) => true,
            #[cfg(feature = "opengl")]
            SceneGpu::OpenGl(_) => false,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Plugin systems
// ---------------------------------------------------------------------------

pub fn init_flo_scene_renderer(world: &mut World) {
    let config = world.resource::<crate::plugin::FloConfig>().clone();
    if config.engine != RenderEngine::Flo {
        return;
    }

    let (handle, width, height) = {
        let mut q =
            world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (h, w) = match q.single(world) {
            Ok(v) => v,
            Err(_) => {
                eprintln!("flo: no primary window for scene renderer");
                return;
            }
        };
        (
            h.clone(),
            w.physical_width().max(1),
            w.physical_height().max(1),
        )
    };

    // Bevy defaults to Msaa::Sample4; honor the camera's setting at startup.
    let msaa = {
        let mut q = world.query_filtered::<Option<&Msaa>, With<Camera3d>>();
        match q.iter(world).next().flatten() {
            Some(Msaa::Off) => 1,
            Some(Msaa::Sample2) => 2,
            Some(Msaa::Sample8) => 8,
            _ => 4,
        }
    };

    match FloSceneRenderer::new(config.backend, &handle, width, height, msaa) {
        Ok(r) => world.insert_non_send(r),
        Err(e) => eprintln!("flo: failed to create scene renderer: {e}"),
    }
}

/// Once-per-category warnings for whole features flo does not draw.
pub fn flo_diagnostics(
    mut warned: Local<u8>,
    cams_2d: Query<(), With<Camera2d>>,
    ui_nodes: Query<(), With<bevy::ui::Node>>,
) {
    if *warned & 1 == 0 && !cams_2d.is_empty() {
        warn!("flo: Camera2d found; flo renders 3D only (2D/sprites are not drawn)");
        *warned |= 1;
    }
    if *warned & 2 == 0 && !ui_nodes.is_empty() {
        warn!("flo: bevy_ui nodes found; UI is not drawn (use the egui integration)");
        *warned |= 2;
    }
}

/// Asset-change readers bundled so `flo_render_scene` stays within Bevy's
/// 16-parameter system limit.
#[derive(bevy::ecs::system::SystemParam)]
pub struct AssetInval<'w, 's> {
    images: MessageReader<'w, 's, AssetEvent<Image>>,
    meshes: MessageReader<'w, 's, AssetEvent<Mesh>>,
}

/// Light queries bundled to save system-parameter slots.
#[derive(bevy::ecs::system::SystemParam)]
pub struct LightQueries<'w, 's> {
    dir: Query<
        'w,
        's,
        (
            &'static DirectionalLight,
            &'static GlobalTransform,
            Option<&'static InheritedVisibility>,
            Option<&'static CascadeShadowConfig>,
        ),
    >,
    point: Query<
        'w,
        's,
        (
            &'static PointLight,
            &'static GlobalTransform,
            Option<&'static InheritedVisibility>,
        ),
    >,
    spot: Query<
        'w,
        's,
        (
            &'static SpotLight,
            &'static GlobalTransform,
            Option<&'static InheritedVisibility>,
        ),
    >,
}

// Tonemap mode constants (match tonemap.glsl).
const TONEMAP_ACES: f32 = 3.0;
const TONEMAP_TONY: f32 = 6.0;

/// Bevy `Tonemapping` → (shader mode, LUT selection). LUT modes return a
/// `Some(kind)` picking which `TonemappingLuts` handle to bind.
fn tonemap_mode(t: Option<&bevy::core_pipeline::tonemapping::Tonemapping>) -> (f32, Option<LutKind>) {
    use bevy::core_pipeline::tonemapping::Tonemapping as T;
    match t.copied().unwrap_or(T::TonyMcMapface) {
        T::None => (0.0, None),
        T::Reinhard => (1.0, None),
        T::ReinhardLuminance => (2.0, None),
        T::AcesFitted => (TONEMAP_ACES, None),
        T::AgX => (4.0, Some(LutKind::AgX)),
        T::SomewhatBoringDisplayTransform => (5.0, None),
        T::TonyMcMapface => (TONEMAP_TONY, Some(LutKind::Tony)),
        T::BlenderFilmic => (7.0, Some(LutKind::Blender)),
        T::KhronosPbrNeutral => (8.0, None),
    }
}

#[derive(Clone, Copy)]
enum LutKind {
    Tony,
    AgX,
    Blender,
}

#[allow(clippy::too_many_arguments)]
pub fn flo_render_scene(
    renderer: Option<NonSendMut<FloSceneRenderer>>,
    cameras: Query<
        (
            &Camera,
            &GlobalTransform,
            Option<&Projection>,
            Option<&Exposure>,
            Option<&bevy::pbr::DistanceFog>,
            Option<&bevy::light::AmbientLight>,
            Option<&bevy::core_pipeline::tonemapping::Tonemapping>,
            Option<&bevy::camera::visibility::RenderLayers>,
        ),
        With<Camera3d>,
    >,
    mesh_q: Query<(
        &Mesh3d,
        &GlobalTransform,
        Option<&InheritedVisibility>,
        Option<&MeshMaterial3d<StandardMaterial>>,
        Option<&FloSurface>,
        Option<&FloDynamicMesh>,
        Option<&SkinnedMesh>,
        Option<&NotShadowCaster>,
        Option<&NotShadowReceiver>,
        Option<&bevy::camera::primitives::Aabb>,
        Option<&bevy::camera::visibility::NoFrustumCulling>,
        Option<&bevy::camera::visibility::RenderLayers>,
        Option<&bevy::mesh::morph::MeshMorphWeights>,
    )>,
    morph_weights: Query<&bevy::mesh::morph::MorphWeights>,
    mesh_assets: Res<Assets<Mesh>>,
    materials: Res<Assets<StandardMaterial>>,
    images: Res<Assets<Image>>,
    inverse_bindposes: Res<Assets<SkinnedMeshInverseBindposes>>,
    joint_tf: Query<&GlobalTransform>,
    lights: LightQueries,
    ambient: Option<Res<GlobalAmbientLight>>,
    clear_color: Option<Res<ClearColor>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    egui_q: Query<(&bevy_egui::EguiRenderOutput, &bevy_egui::EguiOutput)>,
    tonemap_luts: Option<Res<bevy::core_pipeline::tonemapping::TonemappingLuts>>,
    mut asset_events: AssetInval,
) {
    let Some(mut renderer) = renderer else {
        // Still drain events so a later-created renderer starts clean.
        asset_events.images.clear();
        asset_events.meshes.clear();
        return;
    };

    // Assets changed since last frame → drop stale GPU copies so they re-upload.
    let mut dirty_images: Vec<AssetId<Image>> = Vec::new();
    for ev in asset_events.images.read() {
        if let AssetEvent::Modified { id } | AssetEvent::Removed { id } = ev {
            dirty_images.push(*id);
        }
    }
    let mut dirty_meshes: Vec<AssetId<Mesh>> = Vec::new();
    for ev in asset_events.meshes.read() {
        if let AssetEvent::Modified { id } | AssetEvent::Removed { id } = ev {
            dirty_meshes.push(*id);
        }
    }
    if !dirty_images.is_empty() || !dirty_meshes.is_empty() {
        renderer.invalidate(&dirty_images, &dirty_meshes);
    }

    // bevy_egui output (host adds EguiPlugin; without it the query is empty).
    let egui_paint = egui_q
        .iter()
        .find(|(out, _)| !out.is_empty())
        .map(|(out, meta)| {
            super::egui_bridge::convert(&out.paint_jobs, &out.textures_delta, meta.pixels_per_point)
        });

    let Ok(window) = windows.single() else {
        return;
    };
    if window.physical_width() == 0 || window.physical_height() == 0 {
        return; // minimized
    }
    let viewport = (window.physical_width(), window.physical_height());
    let vsync = matches!(
        window.present_mode,
        bevy::window::PresentMode::AutoVsync
            | bevy::window::PresentMode::Fifo
            | bevy::window::PresentMode::FifoRelaxed
    );
    let aspect = viewport.0 as f32 / viewport.1 as f32;

    // Active camera with the lowest order (Bevy draws ascending order).
    let n_active = cameras.iter().filter(|(cam, ..)| cam.is_active).count();
    if n_active > 1 {
        renderer.warn_once("multi-camera", || {
            format!("{n_active} active Camera3d entities; flo renders only the lowest order")
        });
    }
    let active_cam = cameras
        .iter()
        .filter(|(cam, ..)| cam.is_active)
        .min_by_key(|(cam, ..)| cam.order);

    let Some((camera, cam_tf, projection, exposure, fog, cam_ambient, tonemapping, cam_layers)) =
        active_cam
    else {
        renderer.render_extracted(&ExtractedFrame {
            frame: empty_frame(),
            clear_color: resolve_clear_color(None, clear_color.as_deref()),
            viewport,
            vsync,
            has_shadow: false,
            has_spot_shadow: false,
            has_point_shadow: false,
            groups: Vec::new(),
            egui: egui_paint,
            active_lut: None,
        });
        return;
    };

    let view = cam_tf.to_matrix().inverse();
    let proj = projection_matrix(projection, aspect, renderer.is_vulkan());
    let view_proj = proj * view;
    let cam_pos = cam_tf.translation();
    let cam_forward = cam_tf.forward().as_vec3();

    let exposure = exposure
        .map(|e| e.exposure())
        .unwrap_or_else(bevy_exposure_blender);

    let total_lights =
        lights.dir.iter().count() + lights.point.iter().count() + lights.spot.iter().count();
    if total_lights > MAX_LIGHTS {
        renderer.warn_once("light-overflow", || {
            format!("{total_lights} lights in scene; flo uses the first {MAX_LIGHTS}")
        });
    }
    let (gpu_lights, n_lights, shadow, spot_shadow, point_shadow) =
        extract_lights(&lights.dir, &lights.point, &lights.spot, cam_tf, projection);

    // Tonemapping: mode + LUT (default TonyMcMapface). Upload the LUT once.
    let (tm_mode, lut_kind) = tonemap_mode(tonemapping);
    let mut active_lut: Option<AssetId<Image>> = None;
    let mut lut_dims = 48.0f32;
    if let (Some(kind), Some(luts)) = (lut_kind, tonemap_luts.as_deref()) {
        let handle = match kind {
            LutKind::Tony => &luts.tony_mc_mapface,
            LutKind::AgX => &luts.agx,
            LutKind::Blender => &luts.blender_filmic,
        };
        let id = handle.id();
        if let Some(dims) = renderer.ensure_lut(id, &images) {
            active_lut = Some(id);
            lut_dims = dims as f32;
        }
    }

    // Per-camera AmbientLight overrides the GlobalAmbientLight resource.
    let (amb_color, amb_brightness) = match cam_ambient {
        Some(a) => (a.color, a.brightness),
        None => {
            let g = ambient.as_deref().cloned().unwrap_or_default();
            (g.color, g.brightness)
        }
    };
    let ac = amb_color.to_linear();

    let shadow_params = |s: &Option<ShadowInfo>| {
        s.map(|s| {
            [
                1.0,
                1.0 / SHADOW_MAP_SIZE as f32,
                s.depth_bias,
                s.normal_bias,
            ]
        })
        .unwrap_or([0.0; 4])
    };
    let light_mat = |s: &Option<ShadowInfo>| {
        s.map(|s| s.light_space.to_cols_array_2d())
            .unwrap_or_else(|| Mat4::IDENTITY.to_cols_array_2d())
    };
    let far_mat = |s: &Option<ShadowInfo>| {
        s.map(|s| s.light_space_far.to_cols_array_2d())
            .unwrap_or_else(|| Mat4::IDENTITY.to_cols_array_2d())
    };
    let csm_split = shadow.map(|s| s.split).unwrap_or(f32::MAX);
    let (fog_color, fog_params, fog_inscatter, fog_dir_color) = extract_fog(fog);
    let frame = FrameData {
        view_proj: view_proj.to_cols_array_2d(),
        light_space: light_mat(&shadow),
        light_space_far: far_mat(&shadow),
        spot_light_space: light_mat(&spot_shadow),
        view_pos: [cam_pos.x, cam_pos.y, cam_pos.z, n_lights as f32],
        ambient_exposure: [
            ac.red * amb_brightness,
            ac.green * amb_brightness,
            ac.blue * amb_brightness,
            exposure,
        ],
        shadow_params: shadow_params(&shadow),
        spot_shadow_params: shadow_params(&spot_shadow),
        fog_color,
        fog_params,
        fog_inscatter,
        fog_dir_color,
        tonemap: [tm_mode, lut_dims, 0.0, 0.0],
        csm: [csm_split, 2.0, 0.0, 0.0],
        point_shadow_pos: point_shadow
            .map(|s| [s.pos.x, s.pos.y, s.pos.z, s.inv_range])
            .unwrap_or([0.0; 4]),
        point_shadow_params: point_shadow
            .map(|s| [1.0, 1.0 / SHADOW_MAP_SIZE as f32, s.depth_bias, s.normal_bias])
            .unwrap_or([0.0; 4]),
        point_light_space: point_shadow
            .map(|s| s.faces.map(|m| m.to_cols_array_2d()))
            .unwrap_or([Mat4::IDENTITY.to_cols_array_2d(); 6]),
        lights: gpu_lights,
    };

    // --- Gather draw groups ---
    let mut opaque: Vec<DrawGroup> = Vec::new();
    let mut opaque_index: HashMap<GroupKey, usize> = HashMap::new();
    let mut blend: Vec<(f32, DrawGroup)> = Vec::new();

    // Frustum culling (bypass with FLO_DISABLE_CULLING=1) and camera layers.
    let cull_enabled = !std::env::var("FLO_DISABLE_CULLING").is_ok_and(|v| v == "1");
    let planes = frustum_planes(view_proj, cam_pos, cam_forward, 0.05);
    let default_layers = bevy::camera::visibility::RenderLayers::default();
    let cam_layers = cam_layers.unwrap_or(&default_layers);

    for (mesh3d, tf, vis, mat3d, flo_surf, dynamic, skinned, no_cast, no_recv, aabb, no_cull, layers, morph) in
        mesh_q.iter()
    {
        if let Some(v) = vis {
            if !v.get() {
                continue;
            }
        }
        // RenderLayers: draw only if the entity shares a layer with the camera.
        if let Some(l) = layers {
            if !l.intersects(cam_layers) {
                continue;
            }
        }
        let Some(bevy_mesh) = mesh_assets.get(&mesh3d.0) else {
            continue;
        };
        let topology = match bevy_mesh.primitive_topology() {
            PrimitiveTopology::LineList => DrawTopology::Lines,
            PrimitiveTopology::TriangleList => DrawTopology::Triangles,
            other => {
                renderer.warn_once("topology", || {
                    format!("unsupported primitive topology {other:?}; mesh skipped")
                });
                continue;
            }
        };

        // Bevy parity: no known material → not rendered (still-loading handles too).
        let Some(mut mat) = resolve_material(mat3d, flo_surf, &materials) else {
            if mat3d.is_none() && flo_surf.is_none() {
                renderer.warn_once("no-material", || {
                    "Mesh3d without StandardMaterial/FloSurface is not rendered \
                     (custom Material impls are unsupported; attach a FloSurface)"
                        .into()
                });
            }
            continue;
        };
        mat.cast_shadows = no_cast.is_none();
        mat.receive_shadows = no_recv.is_none();
        renderer.ensure_material_images(&mat, &images);

        let id = mesh3d.0.id();
        let model = tf.to_matrix();
        // Morph targets (blendshapes) → CPU dynamic path, applied before skinning.
        let morph_deltas = morph
            .filter(|_| bevy_mesh.morph_targets().is_some())
            .and_then(|mw| {
                let weights: Vec<f32> = match mw {
                    bevy::mesh::morph::MeshMorphWeights::Value { weights } => weights.clone(),
                    bevy::mesh::morph::MeshMorphWeights::Reference(e) => {
                        morph_weights.get(*e).ok()?.weights().to_vec()
                    }
                };
                (weights.iter().any(|&w| w != 0.0)).then_some(weights)
            });
        let is_dynamic = dynamic.is_some() || skinned.is_some() || morph_deltas.is_some();
        let is_blend = mat.alpha.is_transparent();

        // In-frustum for the main pass? (shadow passes ignore this).
        let in_frustum = !cull_enabled
            || no_cull.is_some()
            || match aabb {
                Some(a) => {
                    let (c, r) = world_sphere(a, model);
                    sphere_in_frustum(&planes, c, r)
                }
                None => true, // no AABB → conservative, keep
            };

        if is_dynamic {
            // Dynamic geometry rebuilt each frame — skip when culled entirely.
            if !in_frustum {
                continue;
            }
            let Some(local_mesh) = mesh_data_from_bevy(bevy_mesh) else {
                continue;
            };
            let joint_mats =
                skinned.and_then(|s| build_joint_matrices(s, &joint_tf, &inverse_bindposes));
            let morph_arg = morph_deltas
                .as_ref()
                .zip(bevy_mesh.morph_targets())
                .map(|(w, d)| (w.as_slice(), d.as_slice()));
            let (vertices, indices) =
                transform_mesh(&local_mesh, model, joint_mats.as_deref(), bevy_mesh, morph_arg);
            let group = DrawGroup {
                topology,
                mat,
                source: GroupSource::Dynamic { vertices, indices },
            };
            if is_blend {
                blend.push((depth_key(cam_pos, cam_forward, tf.translation()), group));
            } else {
                opaque.push(group);
            }
            continue;
        }

        // Static: cache CPU mesh once (GPU upload happens in the backend).
        if !renderer.mesh_cache.contains_key(&id) {
            if let Some(data) = mesh_data_from_bevy(bevy_mesh) {
                renderer.mesh_cache.insert(id, data);
            } else {
                continue;
            }
        }

        if is_blend {
            // Transparent objects aren't instanced; cull from main, keep for shadows.
            blend.push((
                depth_key(cam_pos, cam_forward, tf.translation()),
                DrawGroup {
                    topology,
                    mat,
                    source: GroupSource::Static {
                        mesh: id,
                        models: vec![model],
                        visible: vec![in_frustum],
                    },
                },
            ));
        } else {
            let key = GroupKey::new(id, topology, &mat);
            match opaque_index.get(&key) {
                Some(&i) => {
                    if let GroupSource::Static {
                        models, visible, ..
                    } = &mut opaque[i].source
                    {
                        models.push(model);
                        visible.push(in_frustum);
                    }
                }
                None => {
                    opaque_index.insert(key, opaque.len());
                    opaque.push(DrawGroup {
                        topology,
                        mat,
                        source: GroupSource::Static {
                            mesh: id,
                            models: vec![model],
                            visible: vec![in_frustum],
                        },
                    });
                }
            }
        }
    }

    // Blend back-to-front (largest view depth first).
    blend.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut groups = opaque;
    groups.extend(blend.into_iter().map(|(_, g)| g));

    renderer.render_extracted(&ExtractedFrame {
        frame,
        clear_color: resolve_clear_color(Some(camera), clear_color.as_deref()),
        viewport,
        vsync,
        has_shadow: shadow.is_some(),
        has_spot_shadow: spot_shadow.is_some(),
        has_point_shadow: point_shadow.is_some(),
        groups,
        egui: egui_paint,
        active_lut,
    });
}

fn depth_key(cam_pos: Vec3, cam_forward: Vec3, pos: Vec3) -> f32 {
    (pos - cam_pos).dot(cam_forward)
}

/// The 5 culling planes (4 sides + near) as `(normal, d)` with inward normals,
/// in world space. Side planes come from `view_proj` (Gribb-Hartmann, valid for
/// reverse-Z since they only involve x/y clip); the near plane is built from the
/// camera. Far is omitted (Bevy uses infinite projections).
fn frustum_planes(view_proj: Mat4, cam_pos: Vec3, cam_fwd: Vec3, near: f32) -> [Vec4; 5] {
    let row = |i: usize| {
        Vec4::new(
            view_proj.x_axis[i],
            view_proj.y_axis[i],
            view_proj.z_axis[i],
            view_proj.w_axis[i],
        )
    };
    let (r0, r1, r3) = (row(0), row(1), row(3));
    let norm = |p: Vec4| p / p.truncate().length().max(1e-6);
    let n = cam_fwd.normalize_or_zero();
    let near_plane = Vec4::new(n.x, n.y, n.z, -n.dot(cam_pos + n * near));
    [
        norm(r3 + r0), // left
        norm(r3 - r0), // right
        norm(r3 + r1), // bottom
        norm(r3 - r1), // top
        near_plane,
    ]
}

/// World bounding sphere of a mesh AABB under `model`.
fn world_sphere(aabb: &bevy::camera::primitives::Aabb, model: Mat4) -> (Vec3, f32) {
    let center = model.transform_point3(Vec3::from(aabb.center));
    let m3 = Mat3::from_mat4(model);
    let scale = m3
        .x_axis
        .length()
        .max(m3.y_axis.length())
        .max(m3.z_axis.length());
    let radius = Vec3::from(aabb.half_extents).length() * scale;
    (center, radius)
}

fn sphere_in_frustum(planes: &[Vec4; 5], center: Vec3, radius: f32) -> bool {
    planes
        .iter()
        .all(|p| p.truncate().dot(center) + p.w >= -radius)
}

fn empty_frame() -> FrameData {
    FrameData {
        view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        light_space: Mat4::IDENTITY.to_cols_array_2d(),
        light_space_far: Mat4::IDENTITY.to_cols_array_2d(),
        spot_light_space: Mat4::IDENTITY.to_cols_array_2d(),
        view_pos: [0.0; 4],
        ambient_exposure: [80.0, 80.0, 80.0, bevy_exposure_blender()],
        shadow_params: [0.0; 4],
        spot_shadow_params: [0.0; 4],
        fog_color: [0.0; 4],
        fog_params: [0.0; 4],
        fog_inscatter: [0.0; 4],
        fog_dir_color: [0.0; 4],
        tonemap: [TONEMAP_TONY, 48.0, 0.0, 0.0],
        csm: [f32::MAX, 2.0, 0.0, 0.0],
        point_shadow_pos: [0.0; 4],
        point_shadow_params: [0.0; 4],
        point_light_space: [Mat4::IDENTITY.to_cols_array_2d(); 6],
        lights: [GpuLight::zeroed(); MAX_LIGHTS],
    }
}

/// Bevy DistanceFog → frame UBO fields (color, params, inscatter, dir color).
fn extract_fog(fog: Option<&bevy::pbr::DistanceFog>) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    use bevy::pbr::FogFalloff;
    let Some(fog) = fog else {
        return ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    };
    let c = fog.color.to_linear();
    let dc = fog.directional_light_color.to_linear();
    let (mode, params, inscatter_xyz) = match fog.falloff {
        FogFalloff::Linear { start, end } => (1.0, [start, end, 0.0, 0.0], [0.0; 3]),
        FogFalloff::Exponential { density } => (2.0, [density, 0.0, 0.0, 0.0], [0.0; 3]),
        FogFalloff::ExponentialSquared { density } => (3.0, [density, 0.0, 0.0, 0.0], [0.0; 3]),
        FogFalloff::Atmospheric {
            extinction,
            inscattering,
        } => (
            4.0,
            [extinction.x, extinction.y, extinction.z, 0.0],
            [inscattering.x, inscattering.y, inscattering.z],
        ),
    };
    (
        [c.red, c.green, c.blue, mode],
        params,
        [
            inscatter_xyz[0],
            inscatter_xyz[1],
            inscatter_xyz[2],
            fog.directional_light_exponent,
        ],
        [dc.red, dc.green, dc.blue, 0.0],
    )
}

fn resolve_clear_color(camera: Option<&Camera>, res: Option<&ClearColor>) -> [f32; 4] {
    let color = match camera.map(|c| &c.clear_color) {
        Some(ClearColorConfig::Custom(c)) => *c,
        // ClearColorConfig::None: no clear pass in Bevy; we still clear (residual).
        _ => res.map(|r| r.0).unwrap_or_else(|| ClearColor::default().0),
    };
    let l = color.to_linear();
    [l.red, l.green, l.blue, 1.0]
}

/// Point-light cube shadow (6 face matrices into a 6-wide depth atlas).
#[derive(Clone, Copy)]
struct PointShadow {
    faces: [Mat4; 6],
    pos: Vec3,
    inv_range: f32,
    depth_bias: f32,
    normal_bias: f32,
}

#[derive(Clone, Copy)]
struct ShadowInfo {
    /// Cascade 0 (near) light-space matrix; also the single matrix for spots.
    light_space: Mat4,
    /// Cascade 1 (far) — directional CSM only (equals `light_space` otherwise).
    light_space_far: Mat4,
    /// View-space distance where cascade 0 hands off to cascade 1.
    split: f32,
    /// NDC-depth bias subtracted from the reference depth.
    depth_bias: f32,
    /// World-space offset along the surface normal.
    normal_bias: f32,
}

/// Fit an orthographic light box around the slice `[d0, d1]` of the camera
/// frustum, snapped to shadow-map texels to avoid shimmer. Returns the
/// light-space matrix, its world texel size, and its NDC depth range.
fn directional_light_space(
    light_tf: &GlobalTransform,
    cam_tf: &GlobalTransform,
    projection: Option<&Projection>,
    d0: f32,
    d1: f32,
) -> (Mat4, f32, f32) {
    let (fov, aspect, near) = match projection {
        Some(Projection::Perspective(p)) => (p.fov, p.aspect_ratio, p.near),
        _ => (std::f32::consts::FRAC_PI_4, 16.0 / 9.0, 0.1),
    };
    let cam_pos = cam_tf.translation();
    let f = cam_tf.forward().as_vec3();
    let r = cam_tf.right().as_vec3();
    let u = cam_tf.up().as_vec3();
    let mut corners = [Vec3::ZERO; 8];
    for (i, d) in [d0.max(near.max(0.01)), d1].iter().enumerate() {
        let hh = (fov * 0.5).tan() * d;
        let hw = hh * aspect;
        let c = cam_pos + f * *d;
        corners[i * 4] = c + r * hw + u * hh;
        corners[i * 4 + 1] = c - r * hw + u * hh;
        corners[i * 4 + 2] = c + r * hw - u * hh;
        corners[i * 4 + 3] = c - r * hw - u * hh;
    }
    let centroid = corners.iter().sum::<Vec3>() / 8.0;
    let to_light = (-light_tf.forward().as_vec3()).normalize_or_zero();
    let up = if to_light.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let view = Mat4::look_at_rh(centroid + to_light * d1, centroid, up);

    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);
    for c in corners {
        let p = view.transform_point3(c);
        min = min.min(p);
        max = max.max(p);
    }
    let texel = (max.x - min.x).max(max.y - min.y) / SHADOW_MAP_SIZE as f32;
    min.x = (min.x / texel).floor() * texel;
    min.y = (min.y / texel).floor() * texel;
    max.x = min.x + ((max.x - min.x) / texel).ceil() * texel;
    max.y = min.y + ((max.y - min.y) / texel).ceil() * texel;

    // Pull the near plane back so casters behind the slice still cast.
    let z_near = (-max.z - 2.0 * d1).min(-max.z);
    let z_far = -min.z + 1.0;
    let proj = Mat4::orthographic_rh(min.x, max.x, min.y, max.y, z_near, z_far);
    (proj * view, texel, z_far - z_near)
}

#[allow(clippy::type_complexity)]
fn extract_lights(
    dir_lights: &Query<(
        &DirectionalLight,
        &GlobalTransform,
        Option<&InheritedVisibility>,
        Option<&CascadeShadowConfig>,
    )>,
    point_lights: &Query<(&PointLight, &GlobalTransform, Option<&InheritedVisibility>)>,
    spot_lights: &Query<(&SpotLight, &GlobalTransform, Option<&InheritedVisibility>)>,
    cam_tf: &GlobalTransform,
    projection: Option<&Projection>,
) -> (
    [GpuLight; MAX_LIGHTS],
    usize,
    Option<ShadowInfo>,
    Option<ShadowInfo>,
    Option<PointShadow>,
) {
    let mut lights = [GpuLight::zeroed(); MAX_LIGHTS];
    let mut n = 0;
    let mut shadow = None;
    let mut spot_shadow = None;
    let mut point_shadow = None;
    let visible =
        |vis: Option<&InheritedVisibility>| vis.map(|v| v.get()).unwrap_or(true);

    for (light, tf, vis, cascades) in dir_lights.iter() {
        if n >= MAX_LIGHTS || !visible(vis) {
            continue;
        }
        let dir = (-tf.forward().as_vec3()).normalize_or_zero();
        let c = light.color.to_linear();
        let casts = light.shadow_maps_enabled && shadow.is_none();
        if casts {
            let max_dist = cascades
                .and_then(|c| c.bounds.last().copied())
                .unwrap_or(20.0);
            let near = 0.05;
            // Two cascades: near cascade covers the closest ~25% for crisp
            // contact shadows, far cascade the rest (fixes distance "melt").
            let split = near + (max_dist - near) * 0.25;
            let (near_space, texel_world, depth_range) =
                directional_light_space(tf, cam_tf, projection, near, split);
            let (far_space, _, _) =
                directional_light_space(tf, cam_tf, projection, split, max_dist);
            shadow = Some(ShadowInfo {
                light_space: near_space,
                light_space_far: far_space,
                split,
                // Bevy biases are world-space; NDC depth spans depth_range.
                depth_bias: light.shadow_depth_bias.max(0.02) / depth_range.max(0.001),
                normal_bias: light.shadow_normal_bias * texel_world,
            });
        }
        lights[n] = GpuLight {
            pos_range: [0.0; 4],
            dir_type: [dir.x, dir.y, dir.z, 0.0],
            color_shadow: [
                c.red * light.illuminance,
                c.green * light.illuminance,
                c.blue * light.illuminance,
                if casts { 1.0 } else { 0.0 },
            ],
            cone: [0.0; 4],
        };
        n += 1;
    }

    let inv_4pi = 1.0 / (4.0 * std::f32::consts::PI);
    for (pl, tf, vis) in point_lights.iter() {
        if n >= MAX_LIGHTS || !visible(vis) {
            continue;
        }
        let c = pl.color.to_linear();
        let range = pl.range.max(0.001);
        let p = tf.translation();
        // First shadowed point light gets a 6-face cube shadow.
        let has_shadow = pl.shadow_maps_enabled && point_shadow.is_none();
        if has_shadow {
            let texel = 2.0 * range / SHADOW_MAP_SIZE as f32; // 90° fov far-plane texel
            point_shadow = Some(PointShadow {
                faces: point_cube_faces(p, range),
                pos: p,
                inv_range: 1.0 / range,
                depth_bias: pl.shadow_depth_bias.max(0.02) / range,
                normal_bias: pl.shadow_normal_bias * texel * 0.5,
            });
        }
        lights[n] = GpuLight {
            pos_range: [p.x, p.y, p.z, 1.0 / (range * range)],
            dir_type: [0.0, 0.0, 0.0, 1.0],
            color_shadow: [
                c.red * pl.intensity * inv_4pi,
                c.green * pl.intensity * inv_4pi,
                c.blue * pl.intensity * inv_4pi,
                if has_shadow { 1.0 } else { 0.0 },
            ],
            cone: [0.0; 4],
        };
        n += 1;
    }

    for (sl, tf, vis) in spot_lights.iter() {
        if n >= MAX_LIGHTS || !visible(vis) {
            continue;
        }
        let c = sl.color.to_linear();
        let range = sl.range.max(0.001);
        let p = tf.translation();
        let axis = tf.forward().as_vec3(); // light → scene
        let cos_outer = sl.outer_angle.cos();
        let spot_scale = 1.0 / (sl.inner_angle.cos() - cos_outer).max(1e-4);
        let casts = sl.shadow_maps_enabled && spot_shadow.is_none();
        if casts {
            // Perspective map from the light; forward depth (LESS).
            let fov = (sl.outer_angle * 2.0).min(std::f32::consts::PI - 0.01);
            let view = Mat4::look_at_rh(p, p + axis, orthonormal_up(axis));
            let proj = Mat4::perspective_rh(fov, 1.0, 0.05, range);
            // Texel size at the far plane (worst case) drives the normal bias.
            let texel_far = 2.0 * (fov * 0.5).tan() * range / SHADOW_MAP_SIZE as f32;
            let ls = proj * view;
            spot_shadow = Some(ShadowInfo {
                light_space: ls,
                light_space_far: ls, // spot has a single map (no cascades)
                split: f32::MAX,
                depth_bias: sl.shadow_depth_bias.max(0.02) / range,
                // ponytail: far-plane texel over-biases up close; per-fragment
                // texel sizing if peter-panning shows up.
                normal_bias: sl.shadow_normal_bias * texel_far * 0.5,
            });
        }
        lights[n] = GpuLight {
            pos_range: [p.x, p.y, p.z, 1.0 / (range * range)],
            dir_type: [axis.x, axis.y, axis.z, 2.0],
            color_shadow: [
                c.red * sl.intensity * inv_4pi,
                c.green * sl.intensity * inv_4pi,
                c.blue * sl.intensity * inv_4pi,
                if casts { 1.0 } else { 0.0 },
            ],
            cone: [cos_outer, spot_scale, 0.0, 0.0],
        };
        n += 1;
    }

    (lights, n, shadow, spot_shadow, point_shadow)
}

fn orthonormal_up(axis: Vec3) -> Vec3 {
    if axis.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    }
}

/// Point-light cube shadow: the 6 face view-projection matrices in the order
/// +X,-X,+Y,-Y,+Z,-Z (matches scene.frag's face selection). 90° perspective.
fn point_cube_faces(pos: Vec3, range: f32) -> [Mat4; 6] {
    let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.05, range.max(0.1));
    let dirs = [
        (Vec3::X, -Vec3::Y),
        (-Vec3::X, -Vec3::Y),
        (Vec3::Y, Vec3::Z),
        (-Vec3::Y, -Vec3::Z),
        (Vec3::Z, -Vec3::Y),
        (-Vec3::Z, -Vec3::Y),
    ];
    dirs.map(|(d, up)| proj * Mat4::look_at_rh(pos, pos + d, up))
}

// ---------------------------------------------------------------------------
// Material / mesh helpers
// ---------------------------------------------------------------------------

fn resolve_material(
    mat3d: Option<&MeshMaterial3d<StandardMaterial>>,
    flo_surf: Option<&FloSurface>,
    materials: &Assets<StandardMaterial>,
) -> Option<ResolvedMat> {
    if let Some(surf) = flo_surf {
        return Some(ResolvedMat {
            albedo: surf.color,
            emissive: [0.0; 3],
            emissive_weight: 0.0,
            uv_xform: [1.0, 0.0, 0.0, 1.0],
            uv_offset: [0.0, 0.0],
            alpha: if surf.color[3] < 1.0 {
                AlphaKind::Blend
            } else {
                AlphaKind::Opaque
            },
            roughness: 0.5,
            metallic: 0.0,
            reflectance: 0.5,
            unlit: surf.unlit,
            double_sided: true,
            cull_back: false,
            base_id: None,
            mr_id: None,
            normal_id: None,
            ao_id: None,
            emissive_id: None,
            cast_shadows: true,
            receive_shadows: true,
        });
    }
    let m = materials.get(&mat3d?.0)?;
    let c = m.base_color.to_linear();
    let e = m.emissive;
    let uv = m.uv_transform; // Affine2
    Some(ResolvedMat {
        albedo: [c.red, c.green, c.blue, c.alpha],
        emissive: [e.red, e.green, e.blue],
        emissive_weight: m.emissive_exposure_weight,
        uv_xform: [uv.matrix2.x_axis.x, uv.matrix2.x_axis.y, uv.matrix2.y_axis.x, uv.matrix2.y_axis.y],
        uv_offset: [uv.translation.x, uv.translation.y],
        alpha: match m.alpha_mode {
            AlphaMode::Opaque => AlphaKind::Opaque,
            AlphaMode::Mask(c) => AlphaKind::Mask(c),
            AlphaMode::Premultiplied => AlphaKind::Premultiplied,
            AlphaMode::Add => AlphaKind::Add,
            AlphaMode::Multiply => AlphaKind::Multiply,
            // AlphaToCoverage approximated as Blend.
            _ => AlphaKind::Blend,
        },
        roughness: m.perceptual_roughness.clamp(0.089, 1.0),
        metallic: m.metallic.clamp(0.0, 1.0),
        reflectance: m.reflectance.clamp(0.0, 1.0),
        unlit: m.unlit,
        double_sided: m.double_sided,
        cull_back: matches!(m.cull_mode, Some(Face::Back)),
        base_id: m.base_color_texture.as_ref().map(|h| h.id()),
        mr_id: m.metallic_roughness_texture.as_ref().map(|h| h.id()),
        normal_id: m.normal_map_texture.as_ref().map(|h| h.id()),
        ao_id: m.occlusion_texture.as_ref().map(|h| h.id()),
        emissive_id: m.emissive_texture.as_ref().map(|h| h.id()),
        cast_shadows: true,
        receive_shadows: true,
    })
}

fn transform_mesh(
    local_mesh: &MeshData,
    model: Mat4,
    joint_mats: Option<&[Mat4]>,
    bevy_mesh: &Mesh,
    // (weights, target-major morph deltas: `deltas[t * vertex_count + v]`)
    morph: Option<(&[f32], &[bevy::mesh::morph::MorphAttributes])>,
) -> (Vec<Vertex>, Vec<u32>) {
    let vcount = local_mesh.vertices.len();
    let mut vertices = Vec::with_capacity(vcount);
    for (i, v) in local_mesh.vertices.iter().enumerate() {
        // Morph targets displace the base vertex before skinning (glTF order).
        let mut base = *v;
        if let Some((weights, deltas)) = morph {
            let mut p = Vec3::from_array(v.position);
            let mut nrm = Vec3::from_array(v.normal);
            for (t, &w) in weights.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                if let Some(d) = deltas.get(t * vcount + i) {
                    p += Vec3::new(d.position.x, d.position.y, d.position.z) * w;
                    nrm += Vec3::new(d.normal.x, d.normal.y, d.normal.z) * w;
                }
            }
            base.position = p.to_array();
            base.normal = nrm.normalize_or_zero().to_array();
        }
        let (world_pos, world_n) = if let Some(joints) = joint_mats {
            if let Some((ji, jw)) = skin_attrs_at(bevy_mesh, i) {
                skin_transform(&base, joints, ji, jw)
            } else {
                transform_vertex(&base, model)
            }
        } else {
            transform_vertex(&base, model)
        };
        let mut out = base;
        out.position = world_pos.to_array();
        out.normal = world_n.to_array();
        let t = Vec3::from_array([v.tangent[0], v.tangent[1], v.tangent[2]]);
        let tw = Mat3::from_mat4(model).mul_vec3(t).normalize_or_zero();
        out.tangent = [tw.x, tw.y, tw.z, v.tangent[3]];
        vertices.push(out);
    }
    (vertices, local_mesh.indices.clone())
}

fn sampler_from_image(img: &Image) -> crate::scene::texture_data::SamplerDesc {
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler};
    use crate::scene::texture_data::{SamplerDesc, WRAP_CLAMP, WRAP_MIRROR, WRAP_REPEAT};
    let d = match &img.sampler {
        ImageSampler::Descriptor(d) => d.clone(),
        // Bevy resolves Default via ImagePlugin (linear/clamp by default).
        ImageSampler::Default => return SamplerDesc::default(),
    };
    let wrap = |m: ImageAddressMode| match m {
        ImageAddressMode::Repeat => WRAP_REPEAT,
        ImageAddressMode::MirrorRepeat => WRAP_MIRROR,
        _ => WRAP_CLAMP,
    };
    SamplerDesc {
        mag_linear: matches!(d.mag_filter, ImageFilterMode::Linear),
        min_linear: matches!(d.min_filter, ImageFilterMode::Linear),
        wrap_u: wrap(d.address_mode_u),
        wrap_v: wrap(d.address_mode_v),
    }
}

/// Map a Bevy/wgpu format to a flo logical format. For 8-bit RGBA/BGRA the
/// sRGB-ness is taken from `want_srgb` (base color vs data maps); all other
/// formats carry their sRGB variant explicitly. Unknown → None (caller warns).
fn map_tex_format(
    f: bevy::render::render_resource::TextureFormat,
    want_srgb: bool,
) -> Option<crate::scene::texture_data::TexFormat> {
    use bevy::render::render_resource::TextureFormat as F;
    use crate::scene::texture_data::TexFormat as T;
    Some(match f {
        F::Rgba8Unorm | F::Rgba8UnormSrgb => {
            if want_srgb {
                T::Rgba8UnormSrgb
            } else {
                T::Rgba8Unorm
            }
        }
        F::Bgra8Unorm | F::Bgra8UnormSrgb => {
            if want_srgb {
                T::Bgra8UnormSrgb
            } else {
                T::Bgra8Unorm
            }
        }
        F::R8Unorm => T::R8Unorm,
        F::Rg8Unorm => T::Rg8Unorm,
        F::R16Float => T::R16Float,
        F::Rg16Float => T::Rg16Float,
        F::Rgba16Float => T::Rgba16Float,
        F::R32Float => T::R32Float,
        F::Rgba32Float => T::Rgba32Float,
        F::Rgb9e5Ufloat => T::Rgb9e5Ufloat,
        F::Bc1RgbaUnorm => T::Bc1RgbaUnorm,
        F::Bc1RgbaUnormSrgb => T::Bc1RgbaUnormSrgb,
        F::Bc2RgbaUnorm => T::Bc2RgbaUnorm,
        F::Bc2RgbaUnormSrgb => T::Bc2RgbaUnormSrgb,
        F::Bc3RgbaUnorm => T::Bc3RgbaUnorm,
        F::Bc3RgbaUnormSrgb => T::Bc3RgbaUnormSrgb,
        F::Bc4RUnorm => T::Bc4RUnorm,
        F::Bc5RgUnorm => T::Bc5RgUnorm,
        F::Bc6hRgbUfloat => T::Bc6hRgbUfloat,
        F::Bc7RgbaUnorm => T::Bc7RgbaUnorm,
        F::Bc7RgbaUnormSrgb => T::Bc7RgbaUnormSrgb,
        _ => return None,
    })
}

/// Build a `GpuImage` (format + mip chain + sampler) from a Bevy `Image`.
fn image_to_gpu(img: &Image, want_srgb: bool) -> Option<GpuImage> {
    let data = img.data.as_ref()?;
    let w = img.texture_descriptor.size.width;
    let h = img.texture_descriptor.size.height;
    if w == 0 || h == 0 {
        return None;
    }
    let fmt = map_tex_format(img.texture_descriptor.format, want_srgb)?;
    let n = img.texture_descriptor.mip_level_count.max(1);
    let mut mips = Vec::new();
    let mut off = 0usize;
    for level in 0..n {
        let lw = (w >> level).max(1);
        let lh = (h >> level).max(1);
        let sz = fmt.level_bytes(lw, lh);
        if off + sz > data.len() {
            break;
        }
        mips.push(crate::scene::texture_data::MipLevel {
            width: lw,
            height: lh,
            bytes: data[off..off + sz].to_vec(),
        });
        off += sz;
    }
    if mips.is_empty() {
        return None;
    }
    Some(GpuImage {
        format: fmt,
        mips,
        sampler: sampler_from_image(img),
    })
}

fn transform_vertex(v: &Vertex, model: Mat4) -> (Vec3, Vec3) {
    let pos = model.transform_point3(Vec3::from_array(v.position));
    let n = Mat3::from_mat4(model)
        .mul_vec3(Vec3::from_array(v.normal))
        .normalize_or_zero();
    (pos, n)
}

fn skin_attrs_at(mesh: &Mesh, i: usize) -> Option<([u32; 4], [f32; 4])> {
    use bevy::render::mesh::VertexAttributeValues;
    let ji = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)?;
    let jw = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)?;
    let indices = match ji {
        VertexAttributeValues::Uint16x4(v) if i < v.len() => {
            [v[i][0] as u32, v[i][1] as u32, v[i][2] as u32, v[i][3] as u32]
        }
        VertexAttributeValues::Uint32x4(v) if i < v.len() => v[i],
        _ => return None,
    };
    let weights = match jw {
        VertexAttributeValues::Float32x4(v) if i < v.len() => v[i],
        _ => return None,
    };
    Some((indices, weights))
}

fn skin_transform(
    v: &Vertex,
    joints: &[Mat4],
    indices: [u32; 4],
    weights: [f32; 4],
) -> (Vec3, Vec3) {
    let lp = Vec4::new(v.position[0], v.position[1], v.position[2], 1.0);
    let ln = Vec4::new(v.normal[0], v.normal[1], v.normal[2], 0.0);
    let mut pos = Vec3::ZERO;
    let mut nrm = Vec3::ZERO;
    for k in 0..4 {
        let w = weights[k];
        if w <= 0.0 {
            continue;
        }
        let j = indices[k] as usize;
        if j >= joints.len() {
            continue;
        }
        let m = joints[j];
        pos += (m * lp).truncate() * w;
        nrm += (m * ln).truncate() * w;
    }
    (pos, nrm.normalize_or_zero())
}

fn build_joint_matrices(
    skinned: &SkinnedMesh,
    joint_tf: &Query<&GlobalTransform>,
    inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
) -> Option<Vec<Mat4>> {
    let ibm = inverse_bindposes.get(&skinned.inverse_bindposes)?;
    let mut out = Vec::with_capacity(skinned.joints.len());
    for (i, joint_e) in skinned.joints.iter().enumerate() {
        let world = joint_tf.get(*joint_e).ok()?.to_matrix();
        let inv = ibm.get(i).copied().unwrap_or(Mat4::IDENTITY);
        out.push(world * inv);
    }
    Some(out)
}

fn projection_matrix(projection: Option<&Projection>, aspect: f32, vulkan_y_flip: bool) -> Mat4 {
    let mut proj = match projection {
        Some(p) => p.get_clip_from_view(),
        // Reverse-Z like Bevy's PerspectiveProjection.
        None => Mat4::perspective_infinite_reverse_rh(
            std::f32::consts::FRAC_PI_4,
            aspect.max(0.001),
            0.1,
        ),
    };
    if vulkan_y_flip {
        proj.y_axis.y *= -1.0;
    }
    proj
}

fn mesh_data_from_bevy(mesh: &Mesh) -> Option<MeshData> {
    MeshData::from_bevy_mesh(mesh)
}

/// Flatten instance model matrices for all groups, visible-first. Returns the
/// matrix buffer plus, per group, the `main` span (in-frustum instances only)
/// and the `shadow` span (all instances). Dynamic groups use slot 0 (identity).
struct InstanceData {
    matrices: Vec<[[f32; 4]; 4]>,
    /// (first, count) into `matrices` for the main pass (visible only)
    main: Vec<(u32, u32)>,
    /// (first, count) for shadow passes (all instances)
    shadow: Vec<(u32, u32)>,
}

fn build_instance_data(groups: &[DrawGroup]) -> InstanceData {
    let mut matrices: Vec<[[f32; 4]; 4]> = vec![Mat4::IDENTITY.to_cols_array_2d()];
    let mut main = Vec::with_capacity(groups.len());
    let mut shadow = Vec::with_capacity(groups.len());
    for g in groups {
        match &g.source {
            GroupSource::Static {
                models, visible, ..
            } => {
                let first = matrices.len() as u32;
                // Visible instances first, then culled ones.
                let mut n_visible = 0u32;
                for (m, &v) in models.iter().zip(visible.iter()) {
                    if v {
                        matrices.push(m.to_cols_array_2d());
                        n_visible += 1;
                    }
                }
                for (m, &v) in models.iter().zip(visible.iter()) {
                    if !v {
                        matrices.push(m.to_cols_array_2d());
                    }
                }
                main.push((first, n_visible));
                shadow.push((first, models.len() as u32));
            }
            GroupSource::Dynamic { .. } => {
                main.push((0, 1));
                shadow.push((0, 1));
            }
        }
    }
    InstanceData {
        matrices,
        main,
        shadow,
    }
}

// ---------------------------------------------------------------------------
// Vulkan
// ---------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
use ash::vk;
#[cfg(feature = "vulkan")]
use super::vulkan::common::{
    allocate_descriptor_sets, create_buffer, create_descriptor_pool, create_descriptor_set_layout,
    find_memory_type, update_descriptor_sets_texture, update_descriptor_sets_uniform_buffer,
    PipelineBuilder, VulkanCore,
};
#[cfg(feature = "vulkan")]
use super::vulkan::texture::{create_texture_sampler, Texture};
#[cfg(feature = "vulkan")]
use crate::scene::mesh::Vertex as MeshVertex;
#[cfg(feature = "vulkan")]
use crate::util::constants::{MAX_FRAMES_IN_FLIGHT, STENCIL_CLEAR_VALUE};

#[cfg(feature = "vulkan")]
struct VulkanGpuMesh {
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,
    index_count: u32,
}

/// Host-visible buffer that grows on demand (per frame-in-flight slot).
#[cfg(feature = "vulkan")]
struct StreamBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    capacity: u64,
    usage: vk::BufferUsageFlags,
}

#[cfg(feature = "vulkan")]
impl StreamBuf {
    fn new(
        core: &VulkanCore,
        capacity: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (buffer, memory) = create_host_buffer(core, capacity, usage)?;
        Ok(Self {
            buffer,
            memory,
            capacity: capacity.max(256),
            usage,
        })
    }

    fn ensure(&mut self, core: &VulkanCore, needed: u64) -> Result<(), Box<dyn std::error::Error>> {
        if needed <= self.capacity {
            return Ok(());
        }
        unsafe {
            core.device.destroy_buffer(self.buffer, None);
            core.device.free_memory(self.memory, None);
        }
        let cap = needed.next_power_of_two();
        let (b, m) = create_host_buffer(core, cap, self.usage)?;
        self.buffer = b;
        self.memory = m;
        self.capacity = cap;
        Ok(())
    }

    fn upload(&self, core: &VulkanCore, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        unsafe {
            let ptr = core
                .device
                .map_memory(self.memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
                .expect("map stream buffer");
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
            core.device.unmap_memory(self.memory);
        }
    }
}

/// Color/depth targets and render passes for the scene (with optional MSAA
/// resolve) plus a 1-sample UI pass for egui.
#[cfg(feature = "vulkan")]
struct SceneTargets {
    samples: vk::SampleCountFlags,
    main_pass: vk::RenderPass,
    ui_pass: vk::RenderPass,
    msaa_color: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    depth: (vk::Image, vk::DeviceMemory, vk::ImageView),
    main_fbs: Vec<vk::Framebuffer>,
    ui_fbs: Vec<vk::Framebuffer>,
}

#[cfg(feature = "vulkan")]
fn create_target_image(
    core: &VulkanCore,
    format: vk::Format,
    extent: vk::Extent2D,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), Box<dyn std::error::Error>> {
    let device = &core.device;
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .samples(samples);
    let image = unsafe { device.create_image(&info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(find_memory_type(
            &core.instance,
            core.physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
}

#[cfg(feature = "vulkan")]
impl SceneTargets {
    fn new(core: &VulkanCore, samples_u32: u32) -> Result<Self, Box<dyn std::error::Error>> {
        let device = &core.device;
        let samples = if samples_u32 > 1 {
            vk::SampleCountFlags::TYPE_4
        } else {
            vk::SampleCountFlags::TYPE_1
        };
        let color_fmt = core.swapchain_format;
        let msaa = samples != vk::SampleCountFlags::TYPE_1;

        // Main pass: MSAA color+depth with resolve to swapchain, or direct.
        let mut attachments = vec![
            vk::AttachmentDescription::default()
                .format(color_fmt)
                .samples(samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(if msaa {
                    vk::AttachmentStoreOp::DONT_CARE
                } else {
                    vk::AttachmentStoreOp::STORE
                })
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(if msaa {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::PRESENT_SRC_KHR
                }),
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        if msaa {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(color_fmt)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
            );
        }
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let resolve_ref = [vk::AttachmentReference::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref);
        if msaa {
            subpass = subpass.resolve_attachments(&resolve_ref);
        }
        let deps = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .src_access_mask(vk::AccessFlags::empty())
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let subpasses = [subpass];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&deps);
        let main_pass = unsafe { device.create_render_pass(&rp_info, None)? };

        // UI pass: load the resolved swapchain image, paint egui, keep present.
        let ui_attachments = [vk::AttachmentDescription::default()
            .format(color_fmt)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
        let ui_color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let ui_subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&ui_color_ref)];
        let ui_deps = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
        let ui_rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&ui_attachments)
            .subpasses(&ui_subpass)
            .dependencies(&ui_deps);
        let ui_pass = unsafe { device.create_render_pass(&ui_rp_info, None)? };

        let mut targets = Self {
            samples,
            main_pass,
            ui_pass,
            msaa_color: None,
            depth: (vk::Image::null(), vk::DeviceMemory::null(), vk::ImageView::null()),
            main_fbs: Vec::new(),
            ui_fbs: Vec::new(),
        };
        targets.create_sized(core)?;
        Ok(targets)
    }

    /// (Re)create the swapchain-sized images and framebuffers.
    fn create_sized(&mut self, core: &VulkanCore) -> Result<(), Box<dyn std::error::Error>> {
        let device = &core.device;
        let extent = core.swapchain_extent;
        let msaa = self.samples != vk::SampleCountFlags::TYPE_1;

        self.depth = create_target_image(
            core,
            vk::Format::D32_SFLOAT,
            extent,
            self.samples,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
        )?;
        self.msaa_color = if msaa {
            Some(create_target_image(
                core,
                core.swapchain_format,
                extent,
                self.samples,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
            )?)
        } else {
            None
        };

        for &sc_view in &core.swapchain_image_views {
            let views: Vec<vk::ImageView> = match &self.msaa_color {
                Some((_, _, msaa_view)) => vec![*msaa_view, self.depth.2, sc_view],
                None => vec![sc_view, self.depth.2],
            };
            let fb = unsafe {
                device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.main_pass)
                        .attachments(&views)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1),
                    None,
                )?
            };
            self.main_fbs.push(fb);
            let ui_views = [sc_view];
            let ui_fb = unsafe {
                device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.ui_pass)
                        .attachments(&ui_views)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1),
                    None,
                )?
            };
            self.ui_fbs.push(ui_fb);
        }
        Ok(())
    }

    fn destroy_sized(&mut self, device: &ash::Device) {
        unsafe {
            for fb in self.main_fbs.drain(..) {
                device.destroy_framebuffer(fb, None);
            }
            for fb in self.ui_fbs.drain(..) {
                device.destroy_framebuffer(fb, None);
            }
            if self.depth.2 != vk::ImageView::null() {
                device.destroy_image_view(self.depth.2, None);
                device.destroy_image(self.depth.0, None);
                device.free_memory(self.depth.1, None);
            }
            if let Some((img, mem, view)) = self.msaa_color.take() {
                device.destroy_image_view(view, None);
                device.destroy_image(img, None);
                device.free_memory(mem, None);
            }
        }
    }

    fn recreate(&mut self, core: &VulkanCore) -> Result<(), Box<dyn std::error::Error>> {
        self.destroy_sized(&core.device);
        self.create_sized(core)
    }
}

/// Directional shadow map resources (depth-only pass).
#[cfg(feature = "vulkan")]
struct VulkanShadow {
    render_pass: vk::RenderPass,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    framebuffer: vk::Framebuffer,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// Atlas width in cascades (1 = single map, 2 = directional CSM).
    cascades: u32,
}

/// Shadow-pass push constant (matches shaders/shadow.vert).
#[cfg(feature = "vulkan")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowPush {
    light_view_proj: [[f32; 4]; 4],
    light_pos_invrange: [f32; 4],
}

#[cfg(feature = "vulkan")]
impl VulkanShadow {
    fn new(
        core: &VulkanCore,
        cascades: u32,
        vertex_bindings: Vec<vk::VertexInputBindingDescription>,
        vertex_attrs: Vec<vk::VertexInputAttributeDescription>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let device = &core.device;
        let format = vk::Format::D32_SFLOAT;
        // CSM cascades sit side by side in a wider atlas.
        let extent = vk::Extent2D {
            width: SHADOW_MAP_SIZE * cascades,
            height: SHADOW_MAP_SIZE,
        };

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .samples(vk::SampleCountFlags::TYPE_1);
        let image = unsafe { device.create_image(&image_info, None)? };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(find_memory_type(
                &core.instance,
                core.physical_device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?);
        let memory = unsafe { device.allocate_memory(&alloc, None)? };
        unsafe { device.bind_image_memory(image, memory, 0)? };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };

        // PCF comparison sampler; border = lit outside the map.
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .compare_enable(true)
            .compare_op(vk::CompareOp::LESS_OR_EQUAL);
        let sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        // Depth-only render pass, final layout ready for sampling.
        let attachment = vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        let depth_ref = vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .depth_stencil_attachment(&depth_ref);
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_stage_mask(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS)
                .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::LATE_FRAGMENT_TESTS)
                .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags::SHADER_READ),
        ];
        let attachments = [attachment];
        let subpasses = [subpass];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        let render_pass = unsafe { device.create_render_pass(&rp_info, None)? };

        let views = [view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&views)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        let framebuffer = unsafe { device.create_framebuffer(&fb_info, None)? };

        // The scene pass samples this map even before any shadow pass ran:
        // move it out of UNDEFINED once.
        {
            use super::vulkan::texture::{begin_single_time_commands, end_single_time_commands};
            let cb = begin_single_time_commands(device, core.command_pool)?;
            let barrier = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            unsafe {
                device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
            end_single_time_commands(device, core.command_pool, core.graphics_queue, cb)?;
        }

        // Dedicated depth-only shader: light matrix via push constant, no UBO
        // or descriptor sets. Dynamic viewport lets one pipeline draw each
        // cascade / spot / cube face into its atlas region.
        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(std::mem::size_of::<ShadowPush>() as u32);
        let (pipeline, layout) = PipelineBuilder::from_bytes(
            device.clone(),
            SHADOW_VERT_SPV.to_vec(),
            SHADOW_FRAG_SPV.to_vec(),
            extent,
            render_pass,
        )?
        .with_vertex_input(vertex_bindings, vertex_attrs)
        .with_push_constants(vec![push])
        .with_depth_test(true)
        .with_depth_compare(vk::CompareOp::LESS)
        .with_cull_mode(vk::CullModeFlags::NONE)
        .with_color_attachment_count(0)
        .with_depth_bias(2.0, 2.5)
        .with_dynamic_viewport()
        .with_topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .build()?;

        Ok(Self {
            render_pass,
            image,
            memory,
            view,
            sampler,
            framebuffer,
            pipeline,
            layout,
            cascades,
        })
    }
}

#[cfg(feature = "vulkan")]
struct VulkanScene {
    core: VulkanCore,
    targets: SceneTargets,
    shadow: VulkanShadow,
    shadow_spot: VulkanShadow,
    shadow_point: VulkanShadow,
    // (pipeline, layout): blend class {opaque, alpha, premult/add, multiply}
    // × [cull|nocull] + lines
    pipe_tri: [(vk::Pipeline, vk::PipelineLayout); 8],
    pipe_line: (vk::Pipeline, vk::PipelineLayout),
    descriptor_pool: vk::DescriptorPool,
    frame_set_layout: vk::DescriptorSetLayout,
    material_set_layout: vk::DescriptorSetLayout,
    frame_ubos: Vec<StreamBuf>,
    frame_sets: Vec<vk::DescriptorSet>,
    instance_bufs: Vec<StreamBuf>,
    dyn_vertex_bufs: Vec<StreamBuf>,
    dyn_index_bufs: Vec<StreamBuf>,
    sampler: vk::Sampler,
    default_textures: [Texture; 5],
    tex_cache: HashMap<AssetId<Image>, (Texture, vk::Sampler)>,
    sampler_cache: HashMap<crate::scene::texture_data::SamplerDesc, vk::Sampler>,
    set_cache: HashMap<[Option<AssetId<Image>>; 5], vk::DescriptorSet>,
    gpu_mesh_cache: HashMap<AssetId<Mesh>, VulkanGpuMesh>,
    /// 3D tonemapping LUTs, and the fallback bound when no LUT mode is active.
    lut_cache: HashMap<AssetId<Image>, Texture>,
    default_lut: Texture,
    lut_sampler: vk::Sampler,
    /// Texture formats already reported as unsupported (warn once).
    warned_fmt: std::collections::HashSet<String>,
    /// Lazily created when bevy_egui output shows up.
    egui: Option<egui_ash_renderer::Renderer>,
}

/// Bind a shadow map (comparison sampler) at set 0 / `binding`.
#[cfg(feature = "vulkan")]
fn update_descriptor_sets_shadow(
    device: &ash::Device,
    set: vk::DescriptorSet,
    view: vk::ImageView,
    sampler: vk::Sampler,
    binding: u32,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        .image_view(view)
        .sampler(sampler)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

#[cfg(feature = "vulkan")]
fn instance_binding_desc() -> vk::VertexInputBindingDescription {
    vk::VertexInputBindingDescription::default()
        .binding(1)
        .stride(64)
        .input_rate(vk::VertexInputRate::INSTANCE)
}

#[cfg(feature = "vulkan")]
fn instance_attr_descs() -> Vec<vk::VertexInputAttributeDescription> {
    (0..4u32)
        .map(|i| {
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(5 + i)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(i * 16)
        })
        .collect()
}

#[cfg(feature = "vulkan")]
impl VulkanScene {
    fn new(
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Scene owns its color/depth targets (MSAA); core depth is unused.
        let core = VulkanCore::new_with_extent(
            window_handle,
            false,
            vk::Extent2D {
                width: width.max(1),
                height: height.max(1),
            },
        )?;
        let targets = SceneTargets::new(&core, samples)?;

        // Set 0: frame UBO + shadow map. Set 1: material textures.
        let frame_bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 3: tonemapping LUT (sampler3D)
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 4: point-light cube shadow atlas
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let frame_set_layout = create_descriptor_set_layout(&core.device, &frame_bindings)?;

        let mut mat_bindings = Vec::new();
        for b in 0u32..5 {
            mat_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
        }
        let material_set_layout = create_descriptor_set_layout(&core.device, &mat_bindings)?;

        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<MaterialPush>() as u32);

        let mut vertex_bindings = vec![MeshVertex::get_binding_description()];
        vertex_bindings.push(instance_binding_desc());
        let mut vertex_attrs = MeshVertex::get_attribute_descriptions();
        vertex_attrs.extend(instance_attr_descs());

        // Blend factor classes match Bevy's AlphaMode → wgpu blend states.
        let blend_factors = |class: usize| match class {
            1 => Some((
                vk::BlendFactor::SRC_ALPHA,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            )),
            2 => Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA)),
            3 => Some((
                vk::BlendFactor::DST_COLOR,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            )),
            _ => None,
        };
        let build_tri = |class: usize, cull: bool| {
            let mut b = PipelineBuilder::from_bytes(
                core.device.clone(),
                SCENE_VERT_SPV.to_vec(),
                SCENE_FRAG_SPV.to_vec(),
                core.swapchain_extent,
                targets.main_pass,
            )?
            .with_samples(targets.samples)
            .with_vertex_input(vertex_bindings.clone(), vertex_attrs.clone())
            .with_push_constants(vec![push])
            .with_descriptor_sets(vec![frame_set_layout, material_set_layout])
            .with_depth_test(true)
            .with_depth_write(class == 0)
            // Bevy uses reverse-Z infinite projections.
            .with_depth_compare(vk::CompareOp::GREATER_OR_EQUAL)
            .with_cull_mode(if cull {
                vk::CullModeFlags::BACK
            } else {
                vk::CullModeFlags::NONE
            })
            // Y-flip in the projection keeps Bevy CCW meshes CCW in Vulkan framebuffer space.
            .with_front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .with_dynamic_viewport()
            .with_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            if let Some((src, dst)) = blend_factors(class) {
                b = b.with_blend_factors(src, dst);
            }
            b.build()
        };

        let pipe_tri = [
            build_tri(0, true)?,
            build_tri(0, false)?,
            build_tri(1, true)?,
            build_tri(1, false)?,
            build_tri(2, true)?,
            build_tri(2, false)?,
            build_tri(3, true)?,
            build_tri(3, false)?,
        ];

        let pipe_line = PipelineBuilder::from_bytes(
            core.device.clone(),
            SCENE_VERT_SPV.to_vec(),
            SCENE_FRAG_SPV.to_vec(),
            core.swapchain_extent,
            targets.main_pass,
        )?
        .with_samples(targets.samples)
        .with_vertex_input(vertex_bindings.clone(), vertex_attrs.clone())
        .with_push_constants(vec![push])
        .with_descriptor_sets(vec![frame_set_layout, material_set_layout])
        .with_depth_test(true)
        .with_depth_compare(vk::CompareOp::GREATER_OR_EQUAL)
        .with_cull_mode(vk::CullModeFlags::NONE)
        .with_front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .with_dynamic_viewport()
        .with_topology(vk::PrimitiveTopology::LINE_LIST)
        .build()?;

        let sampler = create_texture_sampler(&core.device)?;
        let mk_tex = |data: &TextureData| {
            Texture::create(
                &core.instance,
                &core.device,
                core.physical_device,
                core.command_pool,
                core.graphics_queue,
                data,
            )
        };
        let default_textures = [
            mk_tex(&TextureData::new(vec![255, 255, 255, 255], 1, 1))?, // base (white sRGB)
            mk_tex(&TextureData::new_linear(vec![0, 255, 0, 255], 1, 1))?, // mr: rough=1 metal=0
            mk_tex(&TextureData::new_linear(vec![128, 128, 255, 255], 1, 1))?, // normal +Z
            mk_tex(&TextureData::new_linear(vec![255, 255, 255, 255], 1, 1))?, // ao
            mk_tex(&TextureData::new(vec![255, 255, 255, 255], 1, 1))?, // emissive (white sRGB)
        ];
        // 1³ white default so binding 3 is always valid (analytic tonemap modes).
        let default_lut = Texture::create_3d(
            &core.instance,
            &core.device,
            core.physical_device,
            core.command_pool,
            core.graphics_queue,
            &[255, 255, 255, 255],
            (1, 1, 1),
            crate::scene::texture_data::TexFormat::Rgba8Unorm,
        )?;
        let lut_sampler = super::vulkan::texture::create_sampler_from_desc(
            &core.device,
            &crate::scene::texture_data::SamplerDesc::default(),
        )?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 5 * 256 + 8 * MAX_FRAMES_IN_FLIGHT as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 2 * MAX_FRAMES_IN_FLIGHT as u32,
            },
        ];
        let descriptor_pool = create_descriptor_pool(
            &core.device,
            256 + 2 * MAX_FRAMES_IN_FLIGHT as u32,
            &pool_sizes,
        )?;

        // Directional map is a 2-cascade atlas; spot is a single map.
        let shadow = VulkanShadow::new(&core, 2, vertex_bindings.clone(), vertex_attrs.clone())?;
        let shadow_spot =
            VulkanShadow::new(&core, 1, vertex_bindings.clone(), vertex_attrs.clone())?;
        // Point cube shadow: 6 faces side by side.
        let shadow_point =
            VulkanShadow::new(&core, 6, vertex_bindings.clone(), vertex_attrs.clone())?;

        let ubo_size = std::mem::size_of::<FrameData>() as u64;
        let mut frame_ubos = Vec::new();
        let mut frame_sets = Vec::new();
        let mut instance_bufs = Vec::new();
        let mut dyn_vertex_bufs = Vec::new();
        let mut dyn_index_bufs = Vec::new();
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let ubo = StreamBuf::new(&core, ubo_size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
            let set =
                allocate_descriptor_sets(&core.device, descriptor_pool, &[frame_set_layout])?[0];
            update_descriptor_sets_uniform_buffer(&core.device, set, ubo.buffer, ubo_size, 0);
            update_descriptor_sets_shadow(&core.device, set, shadow.view, shadow.sampler, 1);
            update_descriptor_sets_shadow(
                &core.device,
                set,
                shadow_spot.view,
                shadow_spot.sampler,
                2,
            );
            // binding 3: default LUT (rebound per frame if a LUT mode is active)
            update_descriptor_sets_texture(&core.device, set, default_lut.view, lut_sampler, 3);
            // binding 4: point cube shadow atlas
            update_descriptor_sets_shadow(
                &core.device,
                set,
                shadow_point.view,
                shadow_point.sampler,
                4,
            );
            frame_ubos.push(ubo);
            frame_sets.push(set);
            instance_bufs.push(StreamBuf::new(
                &core,
                64 * 256,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?);
            dyn_vertex_bufs.push(StreamBuf::new(
                &core,
                (std::mem::size_of::<Vertex>() * 256) as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?);
            dyn_index_bufs.push(StreamBuf::new(
                &core,
                (std::mem::size_of::<u32>() * 256) as u64,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?);
        }

        Ok(Self {
            core,
            targets,
            shadow,
            shadow_spot,
            shadow_point,
            pipe_tri,
            pipe_line,
            descriptor_pool,
            frame_set_layout,
            material_set_layout,
            frame_ubos,
            frame_sets,
            instance_bufs,
            dyn_vertex_bufs,
            dyn_index_bufs,
            sampler,
            default_textures,
            tex_cache: HashMap::new(),
            sampler_cache: HashMap::new(),
            set_cache: HashMap::new(),
            gpu_mesh_cache: HashMap::new(),
            lut_cache: HashMap::new(),
            default_lut,
            lut_sampler,
            warned_fmt: std::collections::HashSet::new(),
            egui: None,
        })
    }

    fn ensure_gpu_mesh(
        &mut self,
        id: AssetId<Mesh>,
        cpu: &MeshData,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.gpu_mesh_cache.contains_key(&id) {
            return Ok(());
        }
        let v_size = (std::mem::size_of::<Vertex>() * cpu.vertices.len().max(1)) as u64;
        let i_size = (std::mem::size_of::<u32>() * cpu.indices.len().max(1)) as u64;
        let (vertex_buffer, vertex_memory) =
            create_host_buffer(&self.core, v_size, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        let (index_buffer, index_memory) =
            create_host_buffer(&self.core, i_size, vk::BufferUsageFlags::INDEX_BUFFER)?;
        unsafe {
            if !cpu.vertices.is_empty() {
                let ptr = self
                    .core
                    .device
                    .map_memory(vertex_memory, 0, v_size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(
                    cpu.vertices.as_ptr() as *const u8,
                    ptr as *mut u8,
                    std::mem::size_of_val(cpu.vertices.as_slice()),
                );
                self.core.device.unmap_memory(vertex_memory);
            }
            if !cpu.indices.is_empty() {
                let ptr = self
                    .core
                    .device
                    .map_memory(index_memory, 0, i_size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(
                    cpu.indices.as_ptr() as *const u8,
                    ptr as *mut u8,
                    std::mem::size_of_val(cpu.indices.as_slice()),
                );
                self.core.device.unmap_memory(index_memory);
            }
        }
        self.gpu_mesh_cache.insert(
            id,
            VulkanGpuMesh {
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
                index_count: cpu.indices.len() as u32,
            },
        );
        Ok(())
    }

    fn ensure_image(&mut self, id: AssetId<Image>, images: &Assets<Image>, srgb: bool) {
        if self.tex_cache.contains_key(&id) {
            return;
        }
        let Some(img) = images.get(id) else {
            return;
        };
        // Unmappable or device-unsupported format → white fallback (once/format).
        let gpu = match image_to_gpu(img, srgb) {
            Some(g)
                if super::vulkan::texture::format_supported(
                    &self.core.instance,
                    self.core.physical_device,
                    super::vulkan::texture::vk_format(g.format),
                ) =>
            {
                g
            }
            other => {
                let f = format!("{:?}", img.texture_descriptor.format);
                if self.warned_fmt.insert(f.clone()) {
                    let why = if other.is_some() {
                        "device does not support"
                    } else {
                        "flo cannot map"
                    };
                    eprintln!("flo: {why} texture format {f}; using white fallback");
                }
                GpuImage::rgba8(vec![255, 255, 255, 255], 1, 1, srgb)
            }
        };
        let sampler = match self.sampler_cache.get(&gpu.sampler) {
            Some(&s) => s,
            None => match super::vulkan::texture::create_sampler_from_desc(
                &self.core.device,
                &gpu.sampler,
            ) {
                Ok(s) => {
                    self.sampler_cache.insert(gpu.sampler, s);
                    s
                }
                Err(e) => {
                    eprintln!("flo: sampler {id:?}: {e}");
                    self.sampler
                }
            },
        };
        match Texture::from_gpu_image(
            &self.core.instance,
            &self.core.device,
            self.core.physical_device,
            self.core.command_pool,
            self.core.graphics_queue,
            &gpu,
        ) {
            Ok(tex) => {
                self.tex_cache.insert(id, (tex, sampler));
            }
            Err(e) => eprintln!("flo: texture upload {id:?}: {e}"),
        }
    }

    /// Upload a tonemapping LUT (3D) once, cached by asset id.
    fn ensure_lut(
        &mut self,
        id: AssetId<Image>,
        bytes: &[u8],
        dims: (u32, u32, u32),
        fmt: crate::scene::texture_data::TexFormat,
    ) {
        if self.lut_cache.contains_key(&id) {
            return;
        }
        match Texture::create_3d(
            &self.core.instance,
            &self.core.device,
            self.core.physical_device,
            self.core.command_pool,
            self.core.graphics_queue,
            bytes,
            dims,
            fmt,
        ) {
            Ok(t) => {
                self.lut_cache.insert(id, t);
            }
            Err(e) => eprintln!("flo vulkan LUT upload: {e}"),
        }
    }

    /// Destroy GPU copies of modified/removed assets. Invalidations are rare
    /// (asset re-uploads), so a full idle wait is the simplest safe barrier.
    // ponytail: device_wait_idle stalls; per-frame garbage queue if this ever
    // runs every frame.
    fn invalidate(&mut self, images: &[AssetId<Image>], meshes: &[AssetId<Mesh>]) {
        if images.is_empty() && meshes.is_empty() {
            return;
        }
        unsafe {
            let _ = self.core.device.device_wait_idle();
        }
        for id in images {
            if let Some((tex, _)) = self.tex_cache.remove(id) {
                tex.destroy(&self.core.device);
            }
            // Drop material sets that referenced this texture; freeing returns
            // them to the pool (FREE_DESCRIPTOR_SET) so it never exhausts.
            let stale: Vec<[Option<AssetId<Image>>; 5]> = self
                .set_cache
                .keys()
                .filter(|k| k.iter().any(|s| s.as_ref() == Some(id)))
                .copied()
                .collect();
            for key in stale {
                if let Some(set) = self.set_cache.remove(&key) {
                    let _ = unsafe {
                        self.core
                            .device
                            .free_descriptor_sets(self.descriptor_pool, &[set])
                    };
                }
            }
        }
        for id in meshes {
            if let Some(m) = self.gpu_mesh_cache.remove(id) {
                unsafe {
                    self.core.device.destroy_buffer(m.vertex_buffer, None);
                    self.core.device.free_memory(m.vertex_memory, None);
                    self.core.device.destroy_buffer(m.index_buffer, None);
                    self.core.device.free_memory(m.index_memory, None);
                }
            }
        }
    }

    fn descriptor_for_material(&mut self, mat: &ResolvedMat) -> vk::DescriptorSet {
        let key = [
            mat.base_id,
            mat.mr_id,
            mat.normal_id,
            mat.ao_id,
            mat.emissive_id,
        ];
        if let Some(&set) = self.set_cache.get(&key) {
            return set;
        }
        let Ok(sets) = allocate_descriptor_sets(
            &self.core.device,
            self.descriptor_pool,
            &[self.material_set_layout],
        ) else {
            // Pool exhausted: reuse any cached set rather than crash.
            return *self.set_cache.values().next().expect("no descriptor sets");
        };
        let set = sets[0];
        for (b, id) in key.iter().enumerate() {
            let (view, sampler) = id
                .and_then(|i| self.tex_cache.get(&i).map(|(t, s)| (t.view, *s)))
                .unwrap_or((self.default_textures[b].view, self.sampler));
            update_descriptor_sets_texture(&self.core.device, set, view, sampler, b as u32);
        }
        self.set_cache.insert(key, set);
        set
    }

    fn draw(&mut self, frame: &ExtractedFrame, mesh_cache: &HashMap<AssetId<Mesh>, MeshData>) {
        // Window resized or present mode changed: rebuild swapchain resources.
        let want = vk::Extent2D {
            width: frame.viewport.0,
            height: frame.viewport.1,
        };
        let size_changed = want.width > 0
            && want.height > 0
            && (want.width != self.core.swapchain_extent.width
                || want.height != self.core.swapchain_extent.height);
        let vsync_changed = frame.vsync != self.core.vsync;
        if size_changed || vsync_changed {
            self.core.vsync = frame.vsync;
            if let Err(e) = self
                .core
                .recreate_swapchain(want)
                .and_then(|_| self.targets.recreate(&self.core))
            {
                eprintln!("flo vulkan resize: {e}");
                return;
            }
        }

        // Upload static meshes on first sight.
        for g in &frame.groups {
            if let GroupSource::Static { mesh, .. } = &g.source {
                if let Some(cpu) = mesh_cache.get(mesh) {
                    if let Err(e) = self.ensure_gpu_mesh(*mesh, cpu) {
                        eprintln!("flo vulkan mesh cache: {e}");
                    }
                }
            }
        }

        // Material sets resolved before recording (may allocate).
        let sets: Vec<vk::DescriptorSet> = frame
            .groups
            .iter()
            .map(|g| self.descriptor_for_material(&g.mat))
            .collect();

        let image_index = match self.core.begin_frame() {
            Ok(i) => i,
            Err(e) => {
                eprintln!("flo vulkan begin_frame: {e}");
                return;
            }
        };
        let slot = self.core.current_frame;

        // Rebind this slot's LUT (binding 3) to the active LUT, or the default.
        // Safe to update: begin_frame waited on this slot's fence.
        let lut_view = frame
            .active_lut
            .and_then(|id| self.lut_cache.get(&id))
            .map(|t| t.view)
            .unwrap_or(self.default_lut.view);
        update_descriptor_sets_texture(
            &self.core.device,
            self.frame_sets[slot],
            lut_view,
            self.lut_sampler,
            3,
        );

        // Per-slot uploads (safe: begin_frame waited on this slot's fence).
        let inst = build_instance_data(&frame.groups);
        let spans = &inst.main;
        let inst_bytes: &[u8] = bytemuck::cast_slice(&inst.matrices);
        if let Err(e) = self.instance_bufs[slot].ensure(&self.core, inst_bytes.len() as u64) {
            eprintln!("flo vulkan instance buffer: {e}");
            return;
        }
        self.instance_bufs[slot].upload(&self.core, inst_bytes);

        // Dynamic geometry packed into one stream buffer.
        let mut dyn_v: Vec<Vertex> = Vec::new();
        let mut dyn_i: Vec<u32> = Vec::new();
        let mut dyn_spans: HashMap<usize, (u32, u32)> = HashMap::new();
        for (gi, g) in frame.groups.iter().enumerate() {
            if let GroupSource::Dynamic { vertices, indices } = &g.source {
                if vertices.is_empty() || indices.is_empty() {
                    continue;
                }
                let v_off = dyn_v.len() as u32;
                let i_first = dyn_i.len() as u32;
                dyn_v.extend_from_slice(vertices);
                dyn_i.extend(indices.iter().map(|i| v_off + *i));
                dyn_spans.insert(gi, (i_first, indices.len() as u32));
            }
        }
        if !dyn_v.is_empty() {
            let vb: &[u8] = bytemuck::cast_slice(&dyn_v);
            let ib: &[u8] = bytemuck::cast_slice(&dyn_i);
            if self.dyn_vertex_bufs[slot]
                .ensure(&self.core, vb.len() as u64)
                .and_then(|_| self.dyn_index_bufs[slot].ensure(&self.core, ib.len() as u64))
                .is_err()
            {
                eprintln!("flo vulkan dynamic buffers: resize failed");
                return;
            }
            self.dyn_vertex_bufs[slot].upload(&self.core, vb);
            self.dyn_index_bufs[slot].upload(&self.core, ib);
        }

        // egui: renderer on demand; texture uploads use their own submits.
        if let Some(ep) = &frame.egui {
            if self.egui.is_none() {
                match egui_ash_renderer::Renderer::with_default_allocator(
                    &self.core.instance,
                    self.core.physical_device,
                    self.core.device.clone(),
                    self.targets.ui_pass,
                    egui_ash_renderer::Options {
                        in_flight_frames: MAX_FRAMES_IN_FLIGHT,
                        srgb_framebuffer: true,
                        ..Default::default()
                    },
                ) {
                    Ok(r) => self.egui = Some(r),
                    Err(e) => eprintln!("flo vulkan egui renderer: {e}"),
                }
            }
            if let Some(r) = &mut self.egui {
                if !ep.delta.set.is_empty() {
                    if let Err(e) = r.set_textures(
                        self.core.graphics_queue,
                        self.core.command_pool,
                        ep.delta.set.as_slice(),
                    ) {
                        eprintln!("flo vulkan egui textures: {e}");
                    }
                }
            }
        }

        self.frame_ubos[slot].upload(&self.core, bytemuck::bytes_of(&frame.frame));
        // Shadow matrices are pushed per cascade; y-flip like the Vulkan
        // main projection so the map matches on-screen orientation.
        let flip_y = |m: [[f32; 4]; 4]| {
            let mut ls = Mat4::from_cols_array_2d(&m);
            ls.x_axis.y = -ls.x_axis.y;
            ls.y_axis.y = -ls.y_axis.y;
            ls.z_axis.y = -ls.z_axis.y;
            ls.w_axis.y = -ls.w_axis.y;
            ls
        };
        // Directional: 2 CSM cascades side by side. Spot: 1 map. Point: 6 faces.
        let dir_cascades = [
            flip_y(frame.frame.light_space),
            flip_y(frame.frame.light_space_far),
        ];
        let spot_cascades = [flip_y(frame.frame.spot_light_space)];
        let point_cascades: [Mat4; 6] = std::array::from_fn(|i| flip_y(frame.frame.point_light_space[i]));

        let cb = self.core.command_buffers[image_index as usize];
        let fb = self.targets.main_fbs[image_index as usize];

        unsafe {
            let begin_info = vk::CommandBufferBeginInfo::default();
            self.core
                .device
                .begin_command_buffer(cb, &begin_info)
                .expect("begin cb");

            if frame.has_shadow {
                record_shadow_pass(
                    &self.core,
                    &self.shadow,
                    cb,
                    frame,
                    &dir_cascades,
                    &self.gpu_mesh_cache,
                    self.dyn_vertex_bufs[slot].buffer,
                    self.dyn_index_bufs[slot].buffer,
                    self.instance_bufs[slot].buffer,
                    &inst.shadow,
                    &dyn_spans,
                );
            }
            if frame.has_spot_shadow {
                record_shadow_pass(
                    &self.core,
                    &self.shadow_spot,
                    cb,
                    frame,
                    &spot_cascades,
                    &self.gpu_mesh_cache,
                    self.dyn_vertex_bufs[slot].buffer,
                    self.dyn_index_bufs[slot].buffer,
                    self.instance_bufs[slot].buffer,
                    &inst.shadow,
                    &dyn_spans,
                );
            }
            if frame.has_point_shadow {
                record_shadow_pass(
                    &self.core,
                    &self.shadow_point,
                    cb,
                    frame,
                    &point_cascades,
                    &self.gpu_mesh_cache,
                    self.dyn_vertex_bufs[slot].buffer,
                    self.dyn_index_bufs[slot].buffer,
                    self.instance_bufs[slot].buffer,
                    &inst.shadow,
                    &dyn_spans,
                );
            }

            let clear_values = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: frame.clear_color,
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.0, // reverse-Z: far plane at 0
                        stencil: STENCIL_CLEAR_VALUE,
                    },
                },
                // resolve attachment (loadOp DONT_CARE, value ignored)
                vk::ClearValue::default(),
            ];
            let rp_info = vk::RenderPassBeginInfo::default()
                .render_pass(self.targets.main_pass)
                .framebuffer(fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.core.swapchain_extent,
                })
                .clear_values(&clear_values);
            self.core
                .device
                .cmd_begin_render_pass(cb, &rp_info, vk::SubpassContents::INLINE);

            // Scene pipelines use dynamic viewport/scissor (resize-proof).
            let vp = vk::Viewport::default()
                .width(self.core.swapchain_extent.width as f32)
                .height(self.core.swapchain_extent.height as f32)
                .min_depth(0.0)
                .max_depth(1.0);
            self.core.device.cmd_set_viewport(cb, 0, &[vp]);
            self.core.device.cmd_set_scissor(
                cb,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.core.swapchain_extent,
                }],
            );

            let mut last_pipeline = vk::Pipeline::null();
            for (gi, g) in frame.groups.iter().enumerate() {
                let (pipeline, layout) = match g.topology {
                    DrawTopology::Lines => self.pipe_line,
                    DrawTopology::Triangles => {
                        let idx =
                            g.mat.alpha.blend_class() * 2 + !g.mat.cull_back as usize;
                        self.pipe_tri[idx]
                    }
                };

                let (vb, ib, i_first, i_count) = match &g.source {
                    GroupSource::Static { mesh, .. } => {
                        let Some(gpu) = self.gpu_mesh_cache.get(mesh) else {
                            continue;
                        };
                        (gpu.vertex_buffer, gpu.index_buffer, 0u32, gpu.index_count)
                    }
                    GroupSource::Dynamic { .. } => {
                        let Some(&(first, count)) = dyn_spans.get(&gi) else {
                            continue;
                        };
                        (
                            self.dyn_vertex_bufs[slot].buffer,
                            self.dyn_index_bufs[slot].buffer,
                            first,
                            count,
                        )
                    }
                };
                let (inst_first, inst_count) = spans[gi];

                if pipeline != last_pipeline {
                    self.core.device.cmd_bind_pipeline(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline,
                    );
                    last_pipeline = pipeline;
                }
                self.core.device.cmd_bind_vertex_buffers(
                    cb,
                    0,
                    &[vb, self.instance_bufs[slot].buffer],
                    &[0, inst_first as u64 * 64],
                );
                self.core
                    .device
                    .cmd_bind_index_buffer(cb, ib, 0, vk::IndexType::UINT32);
                let push = MaterialPush::new(&g.mat);
                self.core.device.cmd_push_constants(
                    cb,
                    layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                self.core.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[self.frame_sets[slot], sets[gi]],
                    &[],
                );
                self.core
                    .device
                    .cmd_draw_indexed(cb, i_count, inst_count, i_first, 0, 0);
            }

            self.core.device.cmd_end_render_pass(cb);

            // egui in a 1-sample pass over the resolved swapchain image.
            if let (Some(ep), Some(r)) = (&frame.egui, &mut self.egui) {
                let ui_info = vk::RenderPassBeginInfo::default()
                    .render_pass(self.targets.ui_pass)
                    .framebuffer(self.targets.ui_fbs[image_index as usize])
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: self.core.swapchain_extent,
                    });
                self.core
                    .device
                    .cmd_begin_render_pass(cb, &ui_info, vk::SubpassContents::INLINE);
                if let Err(e) = r.cmd_draw(
                    cb,
                    self.core.swapchain_extent,
                    ep.pixels_per_point,
                    &ep.primitives,
                ) {
                    eprintln!("flo vulkan egui draw: {e}");
                }
                self.core.device.cmd_end_render_pass(cb);
                if !ep.delta.free.is_empty() {
                    if let Err(e) = r.free_textures(&ep.delta.free) {
                        eprintln!("flo vulkan egui free: {e}");
                    }
                }
            }

            self.core.device.end_command_buffer(cb).expect("end cb");
        }

        if let Err(e) = self.core.end_frame(image_index) {
            eprintln!("flo vulkan end_frame: {e}");
        }
    }
}

/// Record one depth-only shadow pass (dir or spot) for all caster groups.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
unsafe fn record_shadow_pass(
    core: &VulkanCore,
    shadow: &VulkanShadow,
    cb: vk::CommandBuffer,
    frame: &ExtractedFrame,
    cascades: &[Mat4],
    gpu_meshes: &HashMap<AssetId<Mesh>, VulkanGpuMesh>,
    dyn_vb: vk::Buffer,
    dyn_ib: vk::Buffer,
    instance_buf: vk::Buffer,
    spans: &[(u32, u32)],
    dyn_spans: &HashMap<usize, (u32, u32)>,
) {
    let atlas_w = SHADOW_MAP_SIZE * shadow.cascades;
    let sp_clear = [vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth: 1.0,
            stencil: 0,
        },
    }];
    let sp_info = vk::RenderPassBeginInfo::default()
        .render_pass(shadow.render_pass)
        .framebuffer(shadow.framebuffer)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: atlas_w,
                height: SHADOW_MAP_SIZE,
            },
        })
        .clear_values(&sp_clear);
    core.device
        .cmd_begin_render_pass(cb, &sp_info, vk::SubpassContents::INLINE);
    core.device
        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, shadow.pipeline);

    // Each cascade renders into its atlas column with its own light matrix.
    for (ci, mat) in cascades.iter().take(shadow.cascades as usize).enumerate() {
        let x = (ci as u32 * SHADOW_MAP_SIZE) as f32;
        core.device.cmd_set_viewport(
            cb,
            0,
            &[vk::Viewport::default()
                .x(x)
                .y(0.0)
                .width(SHADOW_MAP_SIZE as f32)
                .height(SHADOW_MAP_SIZE as f32)
                .min_depth(0.0)
                .max_depth(1.0)],
        );
        core.device.cmd_set_scissor(
            cb,
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D {
                    x: ci as i32 * SHADOW_MAP_SIZE as i32,
                    y: 0,
                },
                extent: vk::Extent2D {
                    width: SHADOW_MAP_SIZE,
                    height: SHADOW_MAP_SIZE,
                },
            }],
        );
        let push = ShadowPush {
            light_view_proj: mat.to_cols_array_2d(),
            light_pos_invrange: [0.0; 4],
        };
        core.device.cmd_push_constants(
            cb,
            shadow.layout,
            vk::ShaderStageFlags::VERTEX,
            0,
            bytemuck::bytes_of(&push),
        );
        for (gi, g) in frame.groups.iter().enumerate() {
            if !g.mat.cast_shadows || g.topology != DrawTopology::Triangles {
                continue;
            }
            let (vb, ib, i_first, i_count) = match &g.source {
                GroupSource::Static { mesh, .. } => {
                    let Some(gpu) = gpu_meshes.get(mesh) else {
                        continue;
                    };
                    (gpu.vertex_buffer, gpu.index_buffer, 0u32, gpu.index_count)
                }
                GroupSource::Dynamic { .. } => {
                    let Some(&(first, count)) = dyn_spans.get(&gi) else {
                        continue;
                    };
                    (dyn_vb, dyn_ib, first, count)
                }
            };
            let (inst_first, inst_count) = spans[gi];
            core.device
                .cmd_bind_vertex_buffers(cb, 0, &[vb, instance_buf], &[0, inst_first as u64 * 64]);
            core.device
                .cmd_bind_index_buffer(cb, ib, 0, vk::IndexType::UINT32);
            core.device
                .cmd_draw_indexed(cb, i_count, inst_count, i_first, 0, 0);
        }
    }
    core.device.cmd_end_render_pass(cb);
}

#[cfg(feature = "vulkan")]
fn create_host_buffer(
    core: &VulkanCore,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), Box<dyn std::error::Error>> {
    create_buffer(
        &core.instance,
        &core.device,
        core.physical_device,
        size.max(256),
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
}

// ---------------------------------------------------------------------------
// OpenGL
// ---------------------------------------------------------------------------

#[cfg(feature = "opengl")]
use glow::HasContext;
#[cfg(feature = "opengl")]
use super::opengl::advanced::{create_context, upload_rgba_texture};

#[cfg(feature = "opengl")]
struct OpenGlGpuMesh {
    vao: glow::VertexArray,
    index_count: i32,
}

#[cfg(feature = "opengl")]
struct GlUniforms {
    albedo: Option<glow::UniformLocation>,
    emissive: Option<glow::UniformLocation>,
    rmur: Option<glow::UniformLocation>,
    flags_mode: Option<glow::UniformLocation>,
    uv_xform: Option<glow::UniformLocation>,
    uv_extra: Option<glow::UniformLocation>,
}

/// MSAA color+depth renderbuffers resolved to the default framebuffer.
#[cfg(feature = "opengl")]
struct GlMsaaTarget {
    fbo: glow::Framebuffer,
    color: glow::Renderbuffer,
    depth: glow::Renderbuffer,
}

#[cfg(feature = "opengl")]
impl GlMsaaTarget {
    unsafe fn new(
        gl: &glow::Context,
        samples: i32,
        width: i32,
        height: i32,
    ) -> Result<Self, String> {
        let color = gl.create_renderbuffer().map_err(|e| e.to_string())?;
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(color));
        gl.renderbuffer_storage_multisample(
            glow::RENDERBUFFER,
            samples,
            glow::SRGB8_ALPHA8,
            width,
            height,
        );
        let depth = gl.create_renderbuffer().map_err(|e| e.to_string())?;
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(depth));
        gl.renderbuffer_storage_multisample(
            glow::RENDERBUFFER,
            samples,
            glow::DEPTH_COMPONENT32F,
            width,
            height,
        );
        let fbo = gl.create_framebuffer().map_err(|e| e.to_string())?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::RENDERBUFFER,
            Some(color),
        );
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(depth),
        );
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            return Err(format!("MSAA FBO incomplete: 0x{status:x}"));
        }
        Ok(Self { fbo, color, depth })
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        gl.delete_renderbuffer(self.color);
        gl.delete_renderbuffer(self.depth);
    }
}

#[cfg(feature = "opengl")]
struct OpenGlScene {
    ctx: super::opengl::context::GlContext,
    program: glow::Program,
    shadow_program: glow::Program,
    shadow_fbo: glow::Framebuffer,
    shadow_tex: glow::Texture,
    shadow_spot_fbo: glow::Framebuffer,
    shadow_spot_tex: glow::Texture,
    shadow_point_fbo: glow::Framebuffer,
    shadow_point_tex: glow::Texture,
    samples: u32,
    msaa: Option<GlMsaaTarget>,
    uniforms: GlUniforms,
    ubo: glow::Buffer,
    instance_vbo: glow::Buffer,
    /// Stream VAO/VBO/EBO for dynamic batches.
    dyn_vao: glow::VertexArray,
    dyn_vbo: glow::Buffer,
    dyn_ebo: glow::Buffer,
    width: u32,
    height: u32,
    /// Current swap interval (start uncapped, matching context init).
    vsync: bool,
    /// Device advertises S3TC/BPTC/RGTC compressed texture support.
    compressed_ok: bool,
    warned_fmt: std::collections::HashSet<String>,
    tex_cache: HashMap<AssetId<Image>, glow::Texture>,
    gpu_mesh_cache: HashMap<AssetId<Mesh>, OpenGlGpuMesh>,
    default_textures: [glow::Texture; 5],
    /// 3D tonemapping LUTs + the 1³ fallback bound on analytic modes.
    lut_cache: HashMap<AssetId<Image>, glow::Texture>,
    default_lut: glow::Texture,
    /// Lazily created when bevy_egui output shows up.
    egui_painter: Option<egui_glow::Painter>,
}

#[cfg(feature = "opengl")]
unsafe fn gl_setup_vertex_attribs(gl: &glow::Context) {
    let stride = std::mem::size_of::<Vertex>() as i32;
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
    gl.enable_vertex_attrib_array(1);
    gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
    gl.enable_vertex_attrib_array(2);
    gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
    gl.enable_vertex_attrib_array(3);
    gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, stride, 32);
    gl.enable_vertex_attrib_array(4);
    gl.vertex_attrib_pointer_f32(4, 4, glow::FLOAT, false, stride, 48);
}

/// Record one depth-only shadow pass (dir or spot) into `fbo`.
/// Leaves the shadow FBO bound; the caller restores main-pass state.
#[cfg(feature = "opengl")]
unsafe fn gl_record_shadow_pass(
    scene: &OpenGlScene,
    fbo: glow::Framebuffer,
    frame: &ExtractedFrame,
    cascades: &[[[f32; 4]; 4]],
    spans: &[(u32, u32)],
) {
    let gl = &scene.ctx.gl;
    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
    gl.depth_mask(true);
    gl.clear_depth_f32(1.0);
    gl.depth_func(glow::LESS);
    gl.clear(glow::DEPTH_BUFFER_BIT);
    gl.disable(glow::BLEND);
    gl.disable(glow::CULL_FACE);
    gl.enable(glow::POLYGON_OFFSET_FILL);
    gl.polygon_offset(2.5, 2.0);
    gl.use_program(Some(scene.shadow_program));
    let mat_loc = gl.get_uniform_location(scene.shadow_program, "u_light_view_proj");

    for (ci, view_proj) in cascades.iter().enumerate() {
        // Each cascade renders into its atlas column.
        gl.viewport(
            ci as i32 * SHADOW_MAP_SIZE as i32,
            0,
            SHADOW_MAP_SIZE as i32,
            SHADOW_MAP_SIZE as i32,
        );
        if let Some(u) = &mat_loc {
            gl.uniform_matrix_4_f32_slice(Some(u), false, bytemuck::cast_slice(view_proj));
        }
        for (gi, g) in frame.groups.iter().enumerate() {
            if !g.mat.cast_shadows || g.topology != DrawTopology::Triangles {
                continue;
            }
            let (inst_first, inst_count) = spans[gi];
            match &g.source {
            GroupSource::Static { mesh, .. } => {
                let Some(gpu) = scene.gpu_mesh_cache.get(mesh) else {
                    continue;
                };
                gl.bind_vertex_array(Some(gpu.vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(scene.instance_vbo));
                gl_setup_instance_attribs(gl, inst_first as i32 * 64);
                gl.draw_elements_instanced(
                    glow::TRIANGLES,
                    gpu.index_count,
                    glow::UNSIGNED_INT,
                    0,
                    inst_count as i32,
                );
            }
            GroupSource::Dynamic { vertices, indices } => {
                if vertices.is_empty() || indices.is_empty() {
                    continue;
                }
                gl.bind_vertex_array(Some(scene.dyn_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(scene.dyn_vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(vertices),
                    glow::DYNAMIC_DRAW,
                );
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(scene.dyn_ebo));
                gl.buffer_data_u8_slice(
                    glow::ELEMENT_ARRAY_BUFFER,
                    bytemuck::cast_slice(indices),
                    glow::DYNAMIC_DRAW,
                );
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(scene.instance_vbo));
                gl_setup_instance_attribs(gl, 0);
                gl.draw_elements_instanced(
                    glow::TRIANGLES,
                    indices.len() as i32,
                    glow::UNSIGNED_INT,
                    0,
                    1,
                );
                }
            }
        }
    }
    gl.disable(glow::POLYGON_OFFSET_FILL);
}

/// Depth texture + FBO (`cascades` columns wide) with comparison sampling.
#[cfg(feature = "opengl")]
unsafe fn gl_create_shadow_target(
    gl: &glow::Context,
    cascades: u32,
) -> Result<(glow::Framebuffer, glow::Texture), Box<dyn std::error::Error>> {
    let tex = gl.create_texture().map_err(|e| e.to_string())?;
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        glow::DEPTH_COMPONENT32F as i32,
        (SHADOW_MAP_SIZE * cascades) as i32,
        SHADOW_MAP_SIZE as i32,
        0,
        glow::DEPTH_COMPONENT,
        glow::FLOAT,
        glow::PixelUnpackData::Slice(None),
    );
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_WRAP_S,
        glow::CLAMP_TO_BORDER as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_WRAP_T,
        glow::CLAMP_TO_BORDER as i32,
    );
    // Outside the map = lit.
    gl.tex_parameter_f32_slice(
        glow::TEXTURE_2D,
        glow::TEXTURE_BORDER_COLOR,
        &[1.0, 1.0, 1.0, 1.0],
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_COMPARE_MODE,
        glow::COMPARE_REF_TO_TEXTURE as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_COMPARE_FUNC,
        glow::LEQUAL as i32,
    );
    let fbo = gl.create_framebuffer().map_err(|e| e.to_string())?;
    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
    gl.framebuffer_texture_2d(
        glow::FRAMEBUFFER,
        glow::DEPTH_ATTACHMENT,
        glow::TEXTURE_2D,
        Some(tex),
        0,
    );
    gl.draw_buffer(glow::NONE);
    gl.read_buffer(glow::NONE);
    let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    if status != glow::FRAMEBUFFER_COMPLETE {
        return Err(format!("shadow FBO incomplete: 0x{status:x}").into());
    }
    Ok((fbo, tex))
}

/// Instance model matrix at attribute locations 5..8 (divisor 1), reading
/// from `instance_vbo` starting at `byte_offset`.
#[cfg(feature = "opengl")]
unsafe fn gl_setup_instance_attribs(gl: &glow::Context, byte_offset: i32) {
    for i in 0..4u32 {
        let loc = 5 + i;
        gl.enable_vertex_attrib_array(loc);
        gl.vertex_attrib_pointer_f32(
            loc,
            4,
            glow::FLOAT,
            false,
            64,
            byte_offset + (i as i32) * 16,
        );
        gl.vertex_attrib_divisor(loc, 1);
    }
}

#[cfg(feature = "opengl")]
impl OpenGlScene {
    fn new(
        window_handle: &RawHandleWrapperHolder,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let msaa = if samples > 1 {
            Some(unsafe {
                GlMsaaTarget::new(&ctx.gl, samples as i32, width.max(1) as i32, height.max(1) as i32)?
            })
        } else {
            None
        };
        let program = unsafe {
            super::opengl::shader::compile_program(
                &ctx.gl,
                &super::opengl::shader::expand_embedded(GL_SCENE_VERT)?,
                &super::opengl::shader::expand_embedded(GL_SCENE_FRAG)?,
            )?
        };

        // Dedicated depth-only program: light matrix via u_light_view_proj.
        let shadow_program = unsafe {
            super::opengl::shader::compile_program(
                &ctx.gl,
                &super::opengl::shader::expand_embedded(GL_SHADOW_VERT)?,
                "#version 330 core\nin vec3 vWorld;\nvoid main() {}\n",
            )?
        };

        // Directional map is a 2-cascade atlas (2× wide); spot is single.
        let (shadow_fbo, shadow_tex) = unsafe { gl_create_shadow_target(&ctx.gl, 2)? };
        let (shadow_spot_fbo, shadow_spot_tex) = unsafe { gl_create_shadow_target(&ctx.gl, 1)? };
        let (shadow_point_fbo, shadow_point_tex) =
            unsafe { gl_create_shadow_target(&ctx.gl, 6)? };

        let (uniforms, ubo, instance_vbo, dyn_vao, dyn_vbo, dyn_ebo) = unsafe {
            let gl = &ctx.gl;
            gl.use_program(Some(program));

            // Frame UBO at binding 0 for both programs.
            if let Some(idx) = gl.get_uniform_block_index(program, "FrameData") {
                gl.uniform_block_binding(program, idx, 0);
            }
            if let Some(idx) = gl.get_uniform_block_index(shadow_program, "FrameData") {
                gl.uniform_block_binding(shadow_program, idx, 0);
            }
            if let Some(u) = gl.get_uniform_location(program, "shadowMap") {
                gl.uniform_1_i32(Some(&u), 5);
            }
            if let Some(u) = gl.get_uniform_location(program, "spotShadowMap") {
                gl.uniform_1_i32(Some(&u), 6);
            }
            if let Some(u) = gl.get_uniform_location(program, "dt_lut") {
                gl.uniform_1_i32(Some(&u), 7);
            }
            if let Some(u) = gl.get_uniform_location(program, "pointShadowMap") {
                gl.uniform_1_i32(Some(&u), 8);
            }
            let ubo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, 0, Some(ubo));

            // Sampler units fixed once.
            for (i, name) in ["baseMap", "mrMap", "normalMap", "aoMap", "emissiveMap"]
                .iter()
                .enumerate()
            {
                if let Some(u) = gl.get_uniform_location(program, name) {
                    gl.uniform_1_i32(Some(&u), i as i32);
                }
            }
            let uniforms = GlUniforms {
                albedo: gl.get_uniform_location(program, "u_albedo"),
                emissive: gl.get_uniform_location(program, "u_emissive"),
                rmur: gl.get_uniform_location(program, "u_rmur"),
                flags_mode: gl.get_uniform_location(program, "u_flags_mode"),
                uv_xform: gl.get_uniform_location(program, "u_uv_xform"),
                uv_extra: gl.get_uniform_location(program, "u_uv_extra"),
            };

            let instance_vbo = gl.create_buffer().map_err(|e| e.to_string())?;

            let dyn_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let dyn_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let dyn_ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(dyn_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(dyn_vbo));
            gl_setup_vertex_attribs(gl);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(dyn_ebo));
            gl.bind_vertex_array(None);

            gl.enable(glow::DEPTH_TEST);
            // Bevy parity: reverse-Z (infinite projections), far plane at 0.
            gl.depth_func(glow::GEQUAL);
            gl.clear_depth_f32(0.0);
            (uniforms, ubo, instance_vbo, dyn_vao, dyn_vbo, dyn_ebo)
        };

        let default_textures = unsafe {
            [
                upload_rgba_texture(&ctx.gl, &TextureData::new(vec![255, 255, 255, 255], 1, 1))?,
                upload_rgba_texture(
                    &ctx.gl,
                    &TextureData::new_linear(vec![0, 255, 0, 255], 1, 1),
                )?,
                upload_rgba_texture(
                    &ctx.gl,
                    &TextureData::new_linear(vec![128, 128, 255, 255], 1, 1),
                )?,
                upload_rgba_texture(
                    &ctx.gl,
                    &TextureData::new_linear(vec![255, 255, 255, 255], 1, 1),
                )?,
                upload_rgba_texture(&ctx.gl, &TextureData::new(vec![255, 255, 255, 255], 1, 1))?,
            ]
        };

        let compressed_ok = {
            let ext = ctx.gl.supported_extensions();
            ext.contains("GL_EXT_texture_compression_s3tc")
                && ext.contains("GL_ARB_texture_compression_bptc")
        };
        // 1³ white default so unit 7 is always a valid sampler3D.
        let default_lut = unsafe {
            super::opengl::advanced::upload_texture_3d(
                &ctx.gl,
                &[255, 255, 255, 255],
                (1, 1, 1),
                crate::scene::texture_data::TexFormat::Rgba8Unorm,
            )?
        };

        Ok(Self {
            ctx,
            program,
            shadow_program,
            shadow_fbo,
            shadow_tex,
            shadow_spot_fbo,
            shadow_spot_tex,
            shadow_point_fbo,
            shadow_point_tex,
            samples,
            msaa,
            uniforms,
            ubo,
            instance_vbo,
            dyn_vao,
            dyn_vbo,
            dyn_ebo,
            width: width.max(1),
            height: height.max(1),
            vsync: false,
            compressed_ok,
            warned_fmt: std::collections::HashSet::new(),
            tex_cache: HashMap::new(),
            gpu_mesh_cache: HashMap::new(),
            default_textures,
            lut_cache: HashMap::new(),
            default_lut,
            egui_painter: None,
        })
    }

    /// Upload a tonemapping LUT (3D) once, cached by asset id.
    fn ensure_lut(
        &mut self,
        id: AssetId<Image>,
        bytes: &[u8],
        dims: (u32, u32, u32),
        fmt: crate::scene::texture_data::TexFormat,
    ) {
        if self.lut_cache.contains_key(&id) {
            return;
        }
        if self.ctx.make_current().is_err() {
            return;
        }
        match unsafe { super::opengl::advanced::upload_texture_3d(&self.ctx.gl, bytes, dims, fmt) } {
            Ok(t) => {
                self.lut_cache.insert(id, t);
            }
            Err(e) => eprintln!("flo gl LUT upload: {e}"),
        }
    }

    /// Delete GPU copies of modified/removed assets (single context: no fence).
    fn invalidate(&mut self, images: &[AssetId<Image>], meshes: &[AssetId<Mesh>]) {
        if images.is_empty() && meshes.is_empty() {
            return;
        }
        if self.ctx.make_current().is_err() {
            return;
        }
        let gl = &self.ctx.gl;
        unsafe {
            for id in images {
                if let Some(tex) = self.tex_cache.remove(id) {
                    gl.delete_texture(tex);
                }
            }
            for id in meshes {
                if let Some(m) = self.gpu_mesh_cache.remove(id) {
                    gl.delete_vertex_array(m.vao);
                }
            }
        }
    }

    fn ensure_gpu_mesh(&mut self, id: AssetId<Mesh>, cpu: &MeshData) {
        if self.gpu_mesh_cache.contains_key(&id) {
            return;
        }
        let gl = &self.ctx.gl;
        unsafe {
            let (Ok(vao), Ok(vbo), Ok(ebo)) = (
                gl.create_vertex_array(),
                gl.create_buffer(),
                gl.create_buffer(),
            ) else {
                eprintln!("flo gl mesh alloc failed");
                return;
            };
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&cpu.vertices),
                glow::STATIC_DRAW,
            );
            gl_setup_vertex_attribs(gl);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&cpu.indices),
                glow::STATIC_DRAW,
            );
            gl.bind_vertex_array(None);
            self.gpu_mesh_cache.insert(
                id,
                OpenGlGpuMesh {
                    vao,
                    index_count: cpu.indices.len() as i32,
                },
            );
        }
    }

    fn ensure_image(&mut self, id: AssetId<Image>, images: &Assets<Image>, srgb: bool) {
        if self.tex_cache.contains_key(&id) {
            return;
        }
        let Some(img) = images.get(id) else {
            return;
        };
        if let Err(e) = self.ctx.make_current() {
            eprintln!("flo gl make_current: {e}");
            return;
        }
        let gpu = match image_to_gpu(img, srgb) {
            Some(g) if !g.format.is_compressed() || self.compressed_ok => g,
            other => {
                let f = format!("{:?}", img.texture_descriptor.format);
                if self.warned_fmt.insert(f.clone()) {
                    let why = if other.is_some() {
                        "GL lacks the extension for"
                    } else {
                        "flo cannot map"
                    };
                    eprintln!("flo gl: {why} texture format {f}; using white fallback");
                }
                GpuImage::rgba8(vec![255, 255, 255, 255], 1, 1, srgb)
            }
        };
        match unsafe { super::opengl::advanced::upload_gpu_image(&self.ctx.gl, &gpu) } {
            Ok(tex) => {
                self.tex_cache.insert(id, tex);
            }
            Err(e) => eprintln!("flo gl tex: {e}"),
        }
    }

    fn draw(&mut self, frame: &ExtractedFrame, mesh_cache: &HashMap<AssetId<Mesh>, MeshData>) {
        if let Err(e) = self.ctx.make_current() {
            eprintln!("flo opengl make_current: {e}");
            return;
        }
        if frame.vsync != self.vsync {
            self.ctx.set_vsync(frame.vsync);
            self.vsync = frame.vsync;
        }
        if frame.viewport.0 > 0
            && frame.viewport.1 > 0
            && frame.viewport != (self.width, self.height)
        {
            self.ctx.resize(frame.viewport.0, frame.viewport.1);
            self.width = frame.viewport.0;
            self.height = frame.viewport.1;
            if self.samples > 1 {
                unsafe {
                    if let Some(old) = self.msaa.take() {
                        old.destroy(&self.ctx.gl);
                    }
                    match GlMsaaTarget::new(
                        &self.ctx.gl,
                        self.samples as i32,
                        self.width as i32,
                        self.height as i32,
                    ) {
                        Ok(t) => self.msaa = Some(t),
                        Err(e) => eprintln!("flo gl msaa resize: {e}"),
                    }
                }
            }
        }
        for g in &frame.groups {
            if let GroupSource::Static { mesh, .. } = &g.source {
                if let Some(cpu) = mesh_cache.get(mesh) {
                    self.ensure_gpu_mesh(*mesh, cpu);
                }
            }
        }

        let inst = build_instance_data(&frame.groups);
        let spans = &inst.main;

        let gl = &self.ctx.gl;
        unsafe {
            // All instance matrices once (shared by shadow + main passes).
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&inst.matrices),
                glow::DYNAMIC_DRAW,
            );

            if frame.has_shadow {
                // GL has no y-flip: light matrices are used as computed.
                let dir = [frame.frame.light_space, frame.frame.light_space_far];
                gl_record_shadow_pass(self, self.shadow_fbo, frame, &dir, &inst.shadow);
            }
            if frame.has_spot_shadow {
                let spot = [frame.frame.spot_light_space];
                gl_record_shadow_pass(self, self.shadow_spot_fbo, frame, &spot, &inst.shadow);
            }
            if frame.has_point_shadow {
                gl_record_shadow_pass(
                    self,
                    self.shadow_point_fbo,
                    frame,
                    &frame.frame.point_light_space,
                    &inst.shadow,
                );
            }
            if frame.has_shadow || frame.has_spot_shadow || frame.has_point_shadow {
                gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                gl.clear_depth_f32(0.0);
                gl.depth_func(glow::GEQUAL);
            }

            // Scene pass target: MSAA FBO (resolved later) or default fb.
            if let Some(msaa) = &self.msaa {
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(msaa.fbo));
            }
            gl.viewport(0, 0, self.width as i32, self.height as i32);
            let c = frame.clear_color;
            gl.clear_color(c[0], c[1], c[2], c[3]);
            gl.depth_mask(true);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

            gl.use_program(Some(self.program));

            // Frame UBO once.
            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.ubo));
            gl.buffer_data_u8_slice(
                glow::UNIFORM_BUFFER,
                bytemuck::bytes_of(&frame.frame),
                glow::DYNAMIC_DRAW,
            );
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, 0, Some(self.ubo));

            // Shadow maps on units 5/6, LUT on 7, point cube atlas on 8.
            gl.active_texture(glow::TEXTURE5);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.shadow_tex));
            gl.active_texture(glow::TEXTURE6);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.shadow_spot_tex));
            gl.active_texture(glow::TEXTURE8);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.shadow_point_tex));
            let lut = frame
                .active_lut
                .and_then(|id| self.lut_cache.get(&id).copied())
                .unwrap_or(self.default_lut);
            gl.active_texture(glow::TEXTURE7);
            gl.bind_texture(glow::TEXTURE_3D, Some(lut));

            let mut cur_class = 0usize;
            gl.disable(glow::BLEND);
            let mut cur_cull = false;
            gl.disable(glow::CULL_FACE);
            gl.front_face(glow::CCW);
            gl.cull_face(glow::BACK);

            for (gi, g) in frame.groups.iter().enumerate() {
                let class = g.mat.alpha.blend_class();
                if class != cur_class {
                    if class == 0 {
                        gl.disable(glow::BLEND);
                        gl.depth_mask(true);
                    } else {
                        gl.enable(glow::BLEND);
                        let (src, dst) = match class {
                            2 => (glow::ONE, glow::ONE_MINUS_SRC_ALPHA),
                            3 => (glow::DST_COLOR, glow::ONE_MINUS_SRC_ALPHA),
                            _ => (glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA),
                        };
                        gl.blend_func(src, dst);
                        gl.depth_mask(false);
                    }
                    cur_class = class;
                }
                let cull = g.mat.cull_back && g.topology == DrawTopology::Triangles;
                if cull != cur_cull {
                    if cull {
                        gl.enable(glow::CULL_FACE);
                    } else {
                        gl.disable(glow::CULL_FACE);
                    }
                    cur_cull = cull;
                }

                let push = MaterialPush::new(&g.mat);
                if let Some(u) = &self.uniforms.albedo {
                    gl.uniform_4_f32_slice(Some(u), &push.albedo);
                }
                if let Some(u) = &self.uniforms.emissive {
                    gl.uniform_4_f32_slice(Some(u), &push.emissive);
                }
                if let Some(u) = &self.uniforms.rmur {
                    gl.uniform_4_f32_slice(Some(u), &push.rmur);
                }
                if let Some(u) = &self.uniforms.flags_mode {
                    gl.uniform_4_f32_slice(Some(u), &push.flags_mode);
                }
                if let Some(u) = &self.uniforms.uv_xform {
                    gl.uniform_4_f32_slice(Some(u), &push.uv_xform);
                }
                if let Some(u) = &self.uniforms.uv_extra {
                    gl.uniform_4_f32_slice(Some(u), &push.uv_extra);
                }

                let ids = [
                    g.mat.base_id,
                    g.mat.mr_id,
                    g.mat.normal_id,
                    g.mat.ao_id,
                    g.mat.emissive_id,
                ];
                for (i, id) in ids.iter().enumerate() {
                    let tex = id
                        .and_then(|t| self.tex_cache.get(&t).copied())
                        .unwrap_or(self.default_textures[i]);
                    gl.active_texture(glow::TEXTURE0 + i as u32);
                    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                }

                let mode = match g.topology {
                    DrawTopology::Triangles => glow::TRIANGLES,
                    DrawTopology::Lines => glow::LINES,
                };
                let (inst_first, inst_count) = spans[gi];

                match &g.source {
                    GroupSource::Static { mesh, .. } => {
                        let Some(gpu) = self.gpu_mesh_cache.get(mesh) else {
                            continue;
                        };
                        gl.bind_vertex_array(Some(gpu.vao));
                        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
                        gl_setup_instance_attribs(gl, inst_first as i32 * 64);
                        gl.draw_elements_instanced(
                            mode,
                            gpu.index_count,
                            glow::UNSIGNED_INT,
                            0,
                            inst_count as i32,
                        );
                    }
                    GroupSource::Dynamic { vertices, indices } => {
                        if vertices.is_empty() || indices.is_empty() {
                            continue;
                        }
                        gl.bind_vertex_array(Some(self.dyn_vao));
                        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.dyn_vbo));
                        gl.buffer_data_u8_slice(
                            glow::ARRAY_BUFFER,
                            bytemuck::cast_slice(vertices),
                            glow::DYNAMIC_DRAW,
                        );
                        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.dyn_ebo));
                        gl.buffer_data_u8_slice(
                            glow::ELEMENT_ARRAY_BUFFER,
                            bytemuck::cast_slice(indices),
                            glow::DYNAMIC_DRAW,
                        );
                        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
                        gl_setup_instance_attribs(gl, 0);
                        gl.draw_elements_instanced(
                            mode,
                            indices.len() as i32,
                            glow::UNSIGNED_INT,
                            0,
                            1,
                        );
                    }
                }
            }
            gl.bind_vertex_array(None);

            // Resolve MSAA into the default framebuffer.
            if let Some(msaa) = &self.msaa {
                gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(msaa.fbo));
                gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
                gl.blit_framebuffer(
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    0,
                    0,
                    self.width as i32,
                    self.height as i32,
                    glow::COLOR_BUFFER_BIT,
                    glow::NEAREST,
                );
                gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            }

            // egui on top of the 3D scene.
            if let Some(ep) = &frame.egui {
                if self.egui_painter.is_none() {
                    match egui_glow::Painter::new(self.ctx.gl.clone(), "", None, false) {
                        Ok(p) => self.egui_painter = Some(p),
                        Err(e) => eprintln!("flo gl egui painter: {e}"),
                    }
                }
                if let Some(p) = &mut self.egui_painter {
                    p.paint_and_update_textures(
                        [self.width, self.height],
                        ep.pixels_per_point,
                        &ep.primitives,
                        &ep.delta,
                    );
                    // egui_glow leaves scissor/blend on and depth/sRGB off.
                    let gl = &self.ctx.gl;
                    gl.disable(glow::SCISSOR_TEST);
                    gl.disable(glow::BLEND);
                    gl.enable(glow::DEPTH_TEST);
                    gl.enable(glow::FRAMEBUFFER_SRGB);
                }
            }
        }
        if let Err(e) = self.ctx.swap_buffers() {
            eprintln!("flo opengl swap: {e}");
        }
    }
}
