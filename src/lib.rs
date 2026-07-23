pub mod constants;
pub mod vulkan_common;
pub mod vulkan_renderer_unified;
pub mod mesh;
pub mod skinned_mesh;
pub mod mesh_textured;
pub mod texture;
pub mod gltf_loader;
pub mod utils;
pub mod fps_logger;
pub mod camera_controller;
pub mod egui_integration;
pub mod memory_pool;

// Re-export ash for use in consuming applications
pub use ash;

use bevy::prelude::*;
use bevy::window::{WindowPlugin, Window};
use bevy::asset::{AssetPlugin, };
use bevy::gltf::{GltfPlugin};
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

pub fn setup_bevy_app() -> App {
    setup_bevy_app_with_window(2560.0, 1440.0, "Flo Engine Example")
}

pub fn setup_bevy_app_with_window(width: f32, height: f32, title: &str) -> App {
    std::env::set_var("RUST_BACKTRACE", "0");

    let mut app = App::new();
    app
        .add_message::<KeyboardFocusLost>()
        .add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            WindowPlugin {
                primary_window: Some(Window {
                    title: title.to_string(),
                    resolution: (width as u32, height as u32).into(),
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
            (MeshPlugin, GltfPlugin::default(), PbrPlugin::default(), GizmoPlugin),
            ScenePlugin,
            AnimationPlugin,
        ));

    app
}
