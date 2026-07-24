use flo::prelude::*;
use bevy::world_serialization::{WorldAssetRoot, WorldSerializationPlugin};
use flo::fps_logger::FpsLogger;
use flo::screenshot::auto_screenshot;

fn main() {
    App::new()
        .add_plugins((
            FloPlugin::default(),
            WorldSerializationPlugin,
        ))
        .add_systems(Startup, setup)
        .add_systems(Update, (rotate_grapes, log_fps, auto_screenshot))
        .run();
}

#[derive(Component)]
struct Grapes;

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
) {
    println!("Setting up scene...");
    
    // Spawn the GLB file as a scene
    commands.spawn((
        WorldAssetRoot(asset_server.load("red_grapes_wjbgdiz_low.glb#Scene0")),
        Transform::from_xyz(0.0, 0.0, 0.0),
        Grapes,
    ));
    println!("Spawned grapes scene");
    
    // Add a camera very close to the grapes
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 0.0, 0.15).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    println!("Camera positioned at (0, 0, 0.15)");
    
    // Add strong lighting
    commands.spawn((
        DirectionalLight {
            illuminance: 30000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -45.0_f32.to_radians(), 45.0_f32.to_radians(), 0.0)),
    ));
    
    // Add additional point light
    commands.spawn((
        PointLight {
            intensity: 2000000.0,
            range: 100.0,
            ..default()
        },
        Transform::from_xyz(2.0, 5.0, 2.0),
    ));
}

fn rotate_grapes(
    mut query: Query<&mut Transform, With<Grapes>>,
    time: Res<Time>,
) {
    for mut transform in query.iter_mut() {
        // Rotate at the same speed as the Vulkan renderer (0.5 radians per second)
        transform.rotation = Quat::from_rotation_y(time.elapsed_secs() * 0.5);
    }
}

fn log_fps(
    mut fps_logger: Local<FpsLogger>,
    time: Res<Time>,
) {
    fps_logger.update(&time);
}
