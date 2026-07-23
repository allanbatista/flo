//! Bevy plugin entry for Flo.

use bevy::prelude::*;
use bevy::window::{PresentMode, WindowPlugin, Window};
use bevy::asset::AssetPlugin;
use bevy::gltf::GltfPlugin;
use bevy::render::RenderPlugin;
use bevy::image::ImagePlugin;
use bevy::render::settings::WgpuSettings;
use bevy::pbr::PbrPlugin;
use bevy::mesh::MeshPlugin;
use bevy::light::LightPlugin;
use bevy::gizmos::GizmoPlugin;
use bevy::camera::CameraPlugin;
use bevy::core_pipeline::CorePipelinePlugin;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::scene::ScenePlugin;
use bevy::transform::TransformPlugin;
use bevy::animation::AnimationPlugin;
use bevy::winit::{WinitPlugin, WinitSettings};
use bevy::a11y::AccessibilityPlugin;
use bevy::input::InputPlugin;
use bevy::input::keyboard::KeyboardFocusLost;

use crate::backend::{
    engine_from_env, preference_from_env, BackendPreference, RenderEngine,
};
use crate::backend::scene_render::{flo_diagnostics, flo_render_scene, init_flo_scene_renderer};

/// Window defaults for Flo examples / host apps.
#[derive(Clone, Debug)]
pub struct FloWindowConfig {
    pub width: f32,
    pub height: f32,
    pub title: String,
    pub present_mode: PresentMode,
}

impl Default for FloWindowConfig {
    fn default() -> Self {
        Self {
            width: 1280.0,
            height: 720.0,
            title: "Flo".into(),
            // Prefer no-vsync without panicking when Immediate is unavailable
            // (Immediate → Mailbox → Fifo fallback). See PresentMode docs.
            present_mode: PresentMode::AutoNoVsync,
        }
    }
}

/// Render-only drop-in plugin for an **existing** Bevy app.
///
/// Keeps the host's `DefaultPlugins` intact; only wgpu drawing is disabled:
///
/// ```ignore
/// App::new()
///     .add_plugins(DefaultPlugins.set(RenderPlugin {
///         render_creation: WgpuSettings { backends: None, ..default() }.into(),
///         ..default()
///     }))
///     .add_plugins(FloRenderPlugin::default())
///     .run();
/// ```
pub struct FloRenderPlugin {
    /// GPU API (`FLO_BACKEND=auto|vulkan|opengl`).
    pub backend: BackendPreference,
}

impl Default for FloRenderPlugin {
    fn default() -> Self {
        Self {
            backend: preference_from_env(BackendPreference::Auto),
        }
    }
}

impl Plugin for FloRenderPlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<FloConfig>() {
            app.insert_resource(FloConfig {
                engine: RenderEngine::Flo,
                backend: self.backend,
            });
        }
        app.add_systems(PostStartup, init_flo_scene_renderer)
            .add_systems(Last, (flo_diagnostics, flo_render_scene));
    }
}

/// Primary Bevy plugin: chooses Bevy wgpu vs Flo (Vulkan/OpenGL) via `BACKEND`.
pub struct FloPlugin {
    /// `BACKEND=bevy|flo` (default flo).
    pub engine: RenderEngine,
    /// GPU API when engine is Flo (`FLO_BACKEND=auto|vulkan|opengl`).
    pub backend: BackendPreference,
    pub window: FloWindowConfig,
}

impl Default for FloPlugin {
    fn default() -> Self {
        Self {
            engine: engine_from_env(RenderEngine::Flo),
            backend: preference_from_env(BackendPreference::Auto),
            window: FloWindowConfig::default(),
        }
    }
}

/// Ensure Bevy finds `./assets` when the binary is run outside `cargo run`
/// (without `CARGO_MANIFEST_DIR`, Bevy defaults to the executable's directory).
fn ensure_asset_root() {
    if std::env::var_os("BEVY_ASSET_ROOT").is_some() {
        return;
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        // SAFETY: single-threaded init before AssetPlugin; same pattern as Bevy examples.
        unsafe { std::env::set_var("BEVY_ASSET_ROOT", manifest) };
        return;
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("assets").is_dir() {
            unsafe { std::env::set_var("BEVY_ASSET_ROOT", cwd) };
        }
    }
}

impl Plugin for FloPlugin {
    fn build(&self, app: &mut App) {
        ensure_asset_root();

        let window = self.window.clone();
        let engine = self.engine;
        let backend = self.backend;

        println!("flo: BACKEND={engine}");

        app.insert_resource(FloConfig { engine, backend })
            .add_message::<KeyboardFocusLost>();

        // Continuous event loop even when unfocused (no 60 Hz low-power throttle).
        app.insert_resource(WinitSettings::continuous());

        match engine {
            RenderEngine::Bevy => {
                app.add_plugins((
                    MinimalPlugins,
                    AssetPlugin::default(),
                    WindowPlugin {
                        primary_window: Some(Window {
                            title: window.title.clone(),
                            resolution: (window.width as u32, window.height as u32).into(),
                            present_mode: window.present_mode,
                            // Lower latency; does not cap FPS by itself.
                            desired_maximum_frame_latency: Some(std::num::NonZero::new(2).unwrap()),
                            ..default()
                        }),
                        ..default()
                    },
                    AccessibilityPlugin,
                    InputPlugin::default(),
                    WinitPlugin::default(),
                    TransformPlugin,
                    CameraPlugin,
                    LightPlugin,
                    RenderPlugin::default(),
                    ImagePlugin::default(),
                    CorePipelinePlugin::default(),
                    ScenePlugin,
                    AnimationPlugin,
                    (
                        MeshPlugin,
                        GltfPlugin::default(),
                        PbrPlugin::default(),
                        GizmoPlugin,
                    ),
                ))
                // Match Flo GLSL tonemap (ACES fitted). Default Camera3d is TonyMcMapface.
                .add_systems(PostStartup, align_bevy_tonemapping);
                println!(
                    "flo: bevy present_mode={:?} winit=Continuous tonemap=AcesFitted",
                    window.present_mode
                );
            }
            RenderEngine::Flo => {
                app.add_plugins((
                    MinimalPlugins,
                    AssetPlugin::default(),
                    WindowPlugin {
                        primary_window: Some(Window {
                            title: window.title,
                            resolution: (window.width as u32, window.height as u32).into(),
                            present_mode: window.present_mode,
                            desired_maximum_frame_latency: Some(std::num::NonZero::new(2).unwrap()),
                            ..default()
                        }),
                        ..default()
                    },
                    AccessibilityPlugin,
                    InputPlugin::default(),
                    WinitPlugin::default(),
                    TransformPlugin,
                    CameraPlugin,
                    LightPlugin,
                    // Keep asset/mesh/gltf/pbr types without drawing via wgpu.
                    RenderPlugin {
                        render_creation: WgpuSettings {
                            backends: None,
                            ..default()
                        }
                        .into(),
                        ..default()
                    },
                    ImagePlugin::default(),
                    CorePipelinePlugin::default(),
                    ScenePlugin,
                    AnimationPlugin,
                    (
                        MeshPlugin,
                        GltfPlugin::default(),
                        PbrPlugin::default(),
                        GizmoPlugin,
                    ),
                ))
                .add_plugins(FloRenderPlugin { backend });
            }
        }
    }
}

/// Align Bevy camera tonemap with Flo (`shaders/common/tonemap.glsl` ACES fitted).
fn align_bevy_tonemapping(mut cameras: Query<&mut Tonemapping, With<Camera3d>>) {
    for mut tonemap in &mut cameras {
        *tonemap = Tonemapping::AcesFitted;
    }
}

/// Stored preference (env applied at plugin default construction).
#[derive(Resource, Clone, Copy, Debug)]
pub struct FloConfig {
    pub engine: RenderEngine,
    pub backend: BackendPreference,
}

impl FloConfig {
    pub fn resolved_kind(&self) -> Result<crate::backend::BackendKind, String> {
        crate::backend::resolve_backend(self.backend)
    }
}
