//! Flo — fast Bevy render backends (Vulkan/ash, OpenGL/glow).
//!
//! ```ignore
//! use flo::prelude::*;
//!
//! App::new()
//!     .add_plugins(FloPlugin::default())
//!     .add_systems(PostStartup, setup)
//!     .run();
//! ```

pub mod backend;
pub mod plugin;
pub mod scene;
pub mod util;

// --- Compatibility re-exports (legacy example paths) ---
#[cfg(feature = "vulkan")]
pub mod vulkan_common {
    pub use crate::backend::vulkan::common::*;
}
#[cfg(feature = "vulkan")]
pub mod vulkan_renderer_unified {
    pub use crate::backend::vulkan::unified::*;
}
#[cfg(feature = "vulkan")]
pub mod egui_integration {
    pub use crate::backend::vulkan::egui::*;
}
#[cfg(feature = "vulkan")]
pub mod memory_pool {
    pub use crate::backend::vulkan::memory_pool::*;
}
pub mod texture {
    pub use crate::scene::texture_data::TextureData;
    #[cfg(feature = "vulkan")]
    pub use crate::backend::vulkan::texture::{
        Texture, begin_single_time_commands, create_image_view, create_texture_sampler,
        end_single_time_commands,
    };
}

pub mod mesh {
    pub use crate::scene::mesh::*;
}
pub mod mesh_textured {
    pub use crate::scene::mesh_textured::*;
}
pub mod skinned_mesh {
    pub use crate::scene::skinned_mesh::*;
}
pub mod gltf_loader {
    pub use crate::scene::gltf_loader::*;
}
pub mod constants {
    pub use crate::util::constants::*;
}
pub mod fps_logger {
    pub use crate::util::fps_logger::*;
}
pub mod screenshot {
    pub use crate::util::screenshot::*;
}
pub mod camera_controller {
    pub use crate::util::camera_controller::*;
}
pub mod utils {
    pub use crate::util::utils::*;
}

// --- Public surface ---
pub use plugin::{FloConfig, FloPlugin, FloRenderPlugin, FloWindowConfig};
pub use backend::flo_components::{FloDynamicMesh, FloSurface};
pub use backend::{
    engine_from_env, resolve_backend, BackendKind, BackendPreference, FloRenderer,
    FloSceneRenderer, RenderEngine,
};

#[cfg(feature = "vulkan")]
pub use ash;

/// Convenient imports for host apps and examples.
pub mod prelude {
    pub use crate::{
        BackendKind, BackendPreference, FloConfig, FloDynamicMesh, FloPlugin, FloRenderPlugin,
        FloRenderer, FloSceneRenderer, FloSurface, FloWindowConfig, RenderEngine,
    };
    pub use bevy::prelude::*;
    pub use bevy::window::{PrimaryWindow, RawHandleWrapperHolder};
}

/// Legacy bootstrap: thin wrapper over [`FloPlugin`].
pub fn setup_bevy_app() -> bevy::app::App {
    setup_bevy_app_with_window(1280.0, 720.0, "Flo Engine Example")
}

/// Legacy bootstrap with window size/title.
pub fn setup_bevy_app_with_window(width: f32, height: f32, title: &str) -> bevy::app::App {
    use bevy::prelude::*;

    let mut app = App::new();
    app.add_plugins(FloPlugin {
        engine: engine_from_env(RenderEngine::Flo),
        backend: BackendPreference::Auto,
        window: FloWindowConfig {
            width,
            height,
            title: title.to_string(),
            ..Default::default()
        },
    });
    app
}
