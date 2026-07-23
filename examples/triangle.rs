use flo::prelude::*;
use flo::fps_logger::FpsLogger;

fn main() {
    App::new()
        .add_plugins(FloPlugin::default())
        .add_systems(PostStartup, setup_renderer)
        .add_systems(
            Update,
            render_frame.run_if(resource_exists::<FloContext>),
        )
        .run();
}

#[derive(Resource)]
struct FloContext {
    renderer: FloRenderer,
    fps_logger: FpsLogger,
}

fn setup_renderer(
    mut commands: Commands,
    config: Res<FloConfig>,
    windows: Query<(Entity, &RawHandleWrapperHolder, &Window), With<PrimaryWindow>>,
) {
    let (_entity, handle_wrapper, window) = windows.single().expect("Failed to get primary window");

    println!("Window size: {:?}x{:?}", window.width(), window.height());
    println!("Window visible: {:?}", window.visible);

    let renderer = FloRenderer::new_simple(
        config.backend,
        handle_wrapper,
        "shaders/triangle.vert.spv",
        "shaders/triangle.frag.spv",
        3,
    )
    .expect("Failed to create Flo renderer");

    commands.insert_resource(FloContext {
        renderer,
        fps_logger: FpsLogger::new(),
    });
}

fn render_frame(mut ctx: ResMut<FloContext>, time: Res<Time>) {
    ctx.fps_logger.update(&time);
    ctx.renderer.render_frame();
}
