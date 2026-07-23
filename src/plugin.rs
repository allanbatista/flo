//! Bevy plugin entry for Flo.

use bevy::prelude::*;
use bevy::window::{WindowPlugin, Window};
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

use crate::backend::{BackendPreference, BackendKind};

/// Window defaults for Flo examples / host apps.
#[derive(Clone, Debug)]
pub struct FloWindowConfig {
    pub width: f32,
    pub height: f32,
    pub title: String,
}

impl Default for FloWindowConfig {
    fn default() -> Self {
        Self {
            width: 2560.0,
            height: 1440.0,
            title: "Flo".into(),
        }
    }
}

/// Primary Bevy plugin: window/input/assets without wgpu, plus backend preference.
pub struct FloPlugin {
    pub backend: BackendPreference,
    pub window: FloWindowConfig,
}

impl Default for FloPlugin {
    fn default() -> Self {
        Self {
            backend: BackendPreference::Auto,
            window: FloWindowConfig::default(),
        }
    }
}

impl Plugin for FloPlugin {
    fn build(&self, app: &mut App) {
        let window = self.window.clone();
        let backend = self.backend;

        app.insert_resource(FloConfig { backend })
            .add_message::<KeyboardFocusLost>()
            .add_plugins((
                MinimalPlugins,
                AssetPlugin::default(),
                WindowPlugin {
                    primary_window: Some(Window {
                        title: window.title,
                        resolution: (window.width as u32, window.height as u32).into(),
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
    }
}

/// Stored preference (env `FLO_BACKEND` still applied at resolve time).
#[derive(Resource, Clone, Copy, Debug)]
pub struct FloConfig {
    pub backend: BackendPreference,
}

impl FloConfig {
    pub fn resolved_kind(&self) -> Result<BackendKind, String> {
        crate::backend::resolve_backend(self.backend)
    }
}
