# Dependências

## Responsabilidade

Registra as dependências que conectam o projeto às APIs Bevy e egui.

## Componentes

- [BEVY_ECOSYSTEM.md](./BEVY_ECOSYSTEM.md): resolução direta de Bevy, `bevy_egui` e `egui`.

## Relações

```mermaid
graph LR
    Project[Cargo.toml] --> Bevy[bevy 0.19]
    Project --> BevyEgui[bevy_egui 0.41]
    Project --> Egui[egui 0.35]
    BevyEgui --> Egui
    Lock[Cargo.lock] --> Bevy
    Lock --> BevyEgui
    Lock --> Egui
```

