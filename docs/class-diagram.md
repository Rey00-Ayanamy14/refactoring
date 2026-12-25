# Диаграмма классов обработки архива

## До рефакторинга

`ProcessingConfig` хранит настройки и четыре координаты обрезки, а `ArchiveResult` — рассчитанное значение. Пара каналов и пиксельное окно передаются как позиционные кортежи. Функции остаются на уровне модуля.

```mermaid
classDiagram
    direction LR

    class ProcessingConfig {
        <<dataclass>>
        +Path root_folder
        +str zip_mask
        +int processes
        +float left
        +float right
        +float bottom
        +float top
        +index_pairs
    }

    class ArchiveResult {
        <<dataclass>>
        +datetime date
        +str archive_name
        +str index_name
        +float mean_value
    }

    class ChannelPairTuple {
        <<tuple[int, int]>>
        +int first_position
        +int second_position
    }

    class PixelWindowTuple {
        <<tuple[int, int, int, int]>>
        +int x_offset
        +int y_offset
        +int width
        +int height
    }

    class ModuleFunctions {
        <<module-level functions>>
        +compute_window_from_coords()
        +read_array_window()
        +calculate_archive_indices()
        +process_one_archive()
    }

    ProcessingConfig "1" --> "0..*" ChannelPairTuple : index_pairs
    ModuleFunctions ..> ProcessingConfig : reads config
    ModuleFunctions ..> PixelWindowTuple : returns and unpacks
    ModuleFunctions ..> ArchiveResult : creates results
```

## После рефакторинга

`Bounds` нормализует и пересекает границы. `PixelWindow` передаёт результат пересчёта в пиксели к `ReadAsArray`. `IndexBandPair` явно задаёт порядок операндов в формуле. Стрелки с подписями функций показывают поток данных в модуле.

```mermaid
classDiagram
    direction LR

    class ProcessingConfig {
        <<dataclass>>
        +Path root_folder
        +str zip_mask
        +int processes
        +float left
        +float right
        +float bottom
        +float top
        +List~IndexBandPair~ index_pairs
    }

    class ArchiveResult {
        <<dataclass>>
        +datetime date
        +str archive_name
        +str index_name
        +float mean_value
    }

    class Bounds {
        <<frozen dataclass>>
        +float left
        +float right
        +float bottom
        +float top
        +from_edges(x1, x2, y1, y2)
        +intersection(other)
        +is_empty
    }

    class PixelWindow {
        <<NamedTuple>>
        +int x_offset
        +int y_offset
        +int width
        +int height
    }

    class IndexBandPair {
        <<NamedTuple>>
        +int first_band_index
        +int second_band_index
    }

    class ModuleFunctions {
        <<module-level functions>>
        +compute_window_from_coords()
        +read_array_window()
        +calculate_archive_indices()
        +process_one_archive()
        +run_processing()
    }

    ProcessingConfig "1" --> "0..*" IndexBandPair : index_pairs
    ModuleFunctions ..> ProcessingConfig : reads config
    ModuleFunctions ..> Bounds : compute_window_from_coords creates and intersects
    ModuleFunctions ..> PixelWindow : compute_window_from_coords returns
    ModuleFunctions ..> PixelWindow : read_array_window reads named fields
    ModuleFunctions ..> IndexBandPair : calculate_archive_indices reads pair order
    ModuleFunctions ..> ArchiveResult : creates results
```

Вызов `ProcessingConfig(..., index_pairs=[(0, 1)])` и передача обычного кортежа в `read_array_window` поддерживаются для совместимости.

