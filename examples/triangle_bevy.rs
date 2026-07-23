use bevy::prelude::*;
use flo::fps_logger::FpsLogger;
use flo::screenshot::auto_screenshot;
use bevy::asset::{AssetPlugin, RenderAssetUsages};
use bevy::render::RenderPlugin;
use bevy::image::ImagePlugin;
use bevy::pbr::PbrPlugin;
use bevy::mesh::MeshPlugin;
use bevy::light::LightPlugin;
use bevy::gizmos::GizmoPlugin;
use bevy::camera::CameraPlugin;
use bevy::gltf::GltfPlugin;
use bevy::core_pipeline::CorePipelinePlugin;
use bevy::winit::WinitPlugin;
use bevy::window::{WindowPlugin, Window, PresentMode};
use bevy::a11y::AccessibilityPlugin;
use bevy::scene::ScenePlugin;
use bevy::transform::TransformPlugin;
use bevy::input::InputPlugin;

fn main() {
    // Bevy 0.19: PbrPlugin requires MeshPlugin (+ Camera/Light/Gizmo).
    App::new()
        .add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            WindowPlugin {
                primary_window: Some(Window {
                    present_mode: PresentMode::Immediate, // Disable vsync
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
            (MeshPlugin, GltfPlugin::default(), PbrPlugin::default(), GizmoPlugin),
        ))
        .add_systems(Startup, setup)
        .add_systems(Update, (log_fps, auto_screenshot))
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    println!("Setting up triangle scene...");
    
    // Create a custom triangle mesh
    let mut mesh = Mesh::new(bevy::render::mesh::PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    
    // Define triangle vertices
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [0.0, 0.5, 0.0],   // Top vertex
            [-0.5, -0.5, 0.0], // Bottom left
            [0.5, -0.5, 0.0],  // Bottom right
        ],
    );
    
    // Add normals
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0, 0.0, 1.0]; 3],
    );
    
    // Add UVs
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![[0.5, 0.0], [0.0, 1.0], [1.0, 1.0]],
    );
    
    // Spawn the triangle (static, no rotation)
    commands.spawn((
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.0, 0.0),
            unlit: true,
            ..default()
        })),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));
    
    // Add a 3D camera
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 0.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    
    println!("Triangle scene setup complete");
}

fn log_fps(
    mut fps_logger: Local<FpsLogger>,
    time: Res<Time>,
) {
    fps_logger.update(&time);
}
