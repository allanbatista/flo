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
use bevy::scene::ScenePlugin;
use bevy::transform::TransformPlugin;
use bevy::animation::AnimationPlugin;
use bevy::winit::WinitPlugin;
use bevy::a11y::AccessibilityPlugin;
use bevy::input::InputPlugin;
use bevy::input::keyboard::KeyboardFocusLost;

use crate::backend::{
    engine_from_env, preference_from_env, BackendPreference, RenderEngine,
};
use crate::backend::scene_render::{flo_render_scene, init_flo_scene_renderer};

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
            present_mode: PresentMode::Immediate,
        }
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
                ));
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
                .add_systems(PostStartup, init_flo_scene_renderer)
                .add_systems(Last, flo_render_scene);
            }
        }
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
