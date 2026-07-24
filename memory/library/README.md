# Biblioteca

## Responsabilidade

Documenta o bootstrap público da aplicação Bevy fornecido pela biblioteca.

## Componentes

- [BEVY_APP_SETUP.md](./BEVY_APP_SETUP.md): criação da `App` com plugins de janela, renderização e cena.
- [VULKAN_EGUI_INTEGRATION.md](./VULKAN_EGUI_INTEGRATION.md): integração UI do renderer Vulkan.

## Relações

```mermaid
graph LR
    Setup[setup_bevy_app] --> SetupWindow[setup_bevy_app_with_window]
    SetupWindow --> App[Bevy App]
    App --> Winit[WinitPlugin]
    VulkanEgui[EguiIntegration] --> LegacyEgui[egui_legacy]
```
