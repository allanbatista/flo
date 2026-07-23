//! Backend-agnostic scene data (meshes, glTF load, CPU textures).

pub mod gltf_loader;
pub mod mesh;
pub mod mesh_textured;
pub mod skinned_loader;
pub mod skinned_mesh;
pub mod texture_data;

pub use texture_data::TextureData;
