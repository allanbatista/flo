use flo::prelude::*;
use flo::fps_logger::FpsLogger;

fn main() {
    App::new()
        .add_plugins(FloPlugin::default())
        .add_systems(PostStartup, setup_renderer)
        .add_systems(Update, render_frame)
        .run();
}

struct FloContext {
    renderer: FloRenderer,
    fps_logger: FpsLogger,
}

fn setup_renderer(world: &mut World) {
    let backend = world.resource::<FloConfig>().backend;

    let (handle, width, height) = {
        let mut q = world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (handle_wrapper, window) = q.single(world).expect("primary window");
        println!("Window size: {:?}x{:?}", window.width(), window.height());
        (
            handle_wrapper.clone(),
            window.physical_width().max(1),
            window.physical_height().max(1),
        )
    };

    let renderer = FloRenderer::new_simple_with_size(
        backend,
        &handle,
        "shaders/cube.vert.spv",
        "shaders/cube.frag.spv",
        36,
        width,
        height,
    )
    .expect("Failed to create Flo renderer");

    world.insert_non_send(FloContext {
        renderer,
        fps_logger: FpsLogger::new(),
    });
}

fn render_frame(mut ctx: NonSendMut<FloContext>, time: Res<Time>) {
    ctx.fps_logger.update(&time);
    ctx.renderer.render_frame();
}
