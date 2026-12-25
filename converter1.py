import re
import glob
import zipfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, NamedTuple, Union

import fnmatch
import numpy as np
import matplotlib.pyplot as plt
from osgeo import gdal, osr
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")
gdal.UseExceptions()

TREND_DEGREE = 2
TREND_SAMPLE_COUNT = 200
Y_PADDING_FRACTION = 0.1
Y_PADDING_FLAT_SERIES = 0.05

@dataclass(frozen=True)
class Bounds:
    left: float
    right: float
    bottom: float
    top: float

    @classmethod
    def from_edges(cls, x1: float, x2: float, y1: float, y2: float) -> "Bounds":
        return cls(min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2))

    def intersection(self, other: "Bounds") -> "Bounds":
        return Bounds(
            left=max(self.left, other.left),
            right=min(self.right, other.right),
            bottom=max(self.bottom, other.bottom),
            top=min(self.top, other.top),
        )

    @property
    def is_empty(self) -> bool:
        return self.left >= self.right or self.bottom >= self.top


class PixelWindow(NamedTuple):
    x_offset: int
    y_offset: int
    width: int
    height: int

class IndexBandPair(NamedTuple):
    first_band_index: int
    second_band_index: int





@dataclass
class ProcessingConfig:
    root_folder: Path
    zip_mask: str = "*.zip"
    processes: int = 4

    # Имена файлов jp2 (шаблоны, по которым ищем в IMG_DATA)
    band_patterns: List[str] = None  # например ["*B04.jp2", "*B08.jp2"]

    # Метрические координаты окна обрезки в целевой СК
    left: float = 0.0
    right: float = 0.0
    bottom: float = 0.0
    top: float = 0.0

    # Пары каналов для индексов: индексы в band_patterns
    # Например [(0, 1)] => ((band[1] - band[0]) / (band[1] + band[0]))
    index_pairs: List[IndexBandPair] = None

    # Постфикс / шаблон даты в имени архива
    date_regex: str = r"(?<=_)(\d{4})(\d{2})(\d{2})"

    # Параметры геометрической трансформации
    target_epsg: int = 32641   # целевая СК (метры)
    target_res: float = 10.0   # размер пиксела в метрах


@dataclass
class ArchiveResult:
    date: datetime
    archive_name: str
    index_name: str
    mean_value: float


def find_archives(cfg: ProcessingConfig) -> List[Path]:
    pattern = str(cfg.root_folder / cfg.zip_mask)
    return [Path(p) for p in glob.glob(pattern)]


def list_jp2_paths_in_zip(zip_path: Path, band_patterns: List[str]) -> Dict[int, str]:
    """
    Возвращает словарь {index_in_band_patterns: internal_path_in_zip}
    только для файлов в IMG_DATA, соответствующих маскам band_patterns.
    """
    result: Dict[int, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [name.replace("\\", "/") for name in zf.namelist()]

    candidates = [
        (name, name.rsplit("/", 1)[-1])
        for name in names
        if "IMG_DATA" in name
    ]

    for i, pattern in enumerate(band_patterns):
        match = next(
            (
                name
                for name, filename in candidates
                if fnmatch.fnmatch(filename, pattern)
            ),
            None,
        )
        if match is not None:
            result[i] = match

    return result

def open_band_from_zip(zip_path: Path, internal_path: str):
    """
    Открывает band из zip через /vsizip/ и возвращает GDAL Dataset.
    """
    vsipath = f"/vsizip/{zip_path.as_posix()}/{internal_path}"
    ds = gdal.Open(vsipath, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Не удалось открыть {vsipath}")
    return ds


def warp_to_target(ds, cfg: ProcessingConfig):
    """
    Геометрически трансформирует источник в целевую СК (target_epsg)
    и на сетку с заданным разрешением (target_res).
    Возвращает GDAL Dataset (VRT в памяти).
    """
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(cfg.target_epsg)

    warped_ds = gdal.Warp(
        "",
        ds,
        format="VRT",
        dstSRS=dst_srs.ExportToWkt(),
        xRes=cfg.target_res,
        yRes=cfg.target_res,
        resampleAlg=gdal.GRA_Bilinear,
        multithread=True,
        errorThreshold=0.0,
        targetAlignedPixels=True,
    )
    if warped_ds is None:
        raise RuntimeError("gdal.Warp вернул None")
    return warped_ds


def compute_window_from_coords(ds, cfg: ProcessingConfig) -> Optional[PixelWindow]:
    """
    Вычисляет окно чтения (x_off, y_off, x_size, y_size) по геотрансформу
    снимка и границам cfg.left, cfg.right, cfg.bottom и cfg.top в целевой
    системе координат.
    """
    gt = ds.GetGeoTransform()
    origin_x = gt[0]
    pixel_w = gt[1]
    origin_y = gt[3]
    pixel_h = gt[5]

    width = ds.RasterXSize
    height = ds.RasterYSize

    image_bounds = Bounds.from_edges(
        origin_x,
        origin_x + width * pixel_w,
        origin_y + height * pixel_h,
        origin_y,
    )
    requested_bounds = Bounds.from_edges(
        cfg.left,
        cfg.right,
        cfg.bottom,
        cfg.top,
    )
    overlap = image_bounds.intersection(requested_bounds)

    if overlap.is_empty:
        print(
            "[WARN] Координаты не пересекаются с тайлом.\n"
            f"  Снимок:   left={image_bounds.left:.2f}, right={image_bounds.right:.2f}, "
            f"bottom={image_bounds.bottom:.2f}, top={image_bounds.top:.2f}\n"
            f"  Запрош.:  left={requested_bounds.left:.2f}, "
            f"right={requested_bounds.right:.2f}, "
            f"bottom={requested_bounds.bottom:.2f}, top={requested_bounds.top:.2f}\n"
            f"  Совпадающие (предложение): НЕТ пересечения."
        )
        return None

    print(
        f"[INFO] Предлагаемые совпадающие координаты пересечения:\n"
        f"  left={overlap.left:.2f}, right={overlap.right:.2f}, "
        f"bottom={overlap.bottom:.2f}, top={overlap.top:.2f}"
    )

    # Переводим пересечение в пиксели
    def world_to_pixel(x, y):
        col = int((x - origin_x) / pixel_w)
        row = int((y - origin_y) / pixel_h)
        return col, row

    x_off_min, y_off_max = world_to_pixel(overlap.left, overlap.bottom)
    x_off_max, y_off_min = world_to_pixel(overlap.right, overlap.top)

    x_off = max(0, min(x_off_min, x_off_max))
    y_off = max(0, min(y_off_min, y_off_max))
    x_size = min(width - x_off, abs(x_off_max - x_off_min))
    y_size = min(height - y_off, abs(y_off_max - y_off_min))

    if x_size <= 0 or y_size <= 0:
        print("[WARN] Пересечение вырождено после перевода в пиксели.")
        return None

    return PixelWindow(
        x_offset=x_off,
        y_offset=y_off,
        width=x_size,
        height=y_size,
    )

def read_array_window(
    ds,
    window: Union[PixelWindow, Tuple[int, int, int, int]],
) -> np.ndarray:
    if not isinstance(window, PixelWindow):
        x_offset, y_offset, width, height = window
        window = PixelWindow(x_offset, y_offset, width, height)

    band = ds.GetRasterBand(1)
    arr = band.ReadAsArray(
        window.x_offset,
        window.y_offset,
        window.width,
        window.height,
    )
    return arr.astype(np.float32)

def compute_index_array(b1: np.ndarray, b2: np.ndarray) -> Optional[np.ndarray]:
    """
    Формула ((n2 - n1) / (n2 + n1)).
    Если хотя бы один знаменатель равен нулю, возвращаем None для этой пары каналов.
    """
    denom = b2 + b1
    if np.any(denom == 0):
        return None
    idx = (b2 - b1) / denom
    return idx

def extract_date_from_name(name: str, regex: str) -> Optional[datetime]:
    date_matches = re.findall(regex, Path(name).stem)
    if not date_matches:
        return None
    year, month, day = date_matches[0]
    return datetime(int(year), int(month), int(day))

def open_and_warp_bands(
    zip_path: Path,
    band_map: Dict[int, str],
    cfg: ProcessingConfig,
) -> Dict[int, gdal.Dataset]:
    """Открывает и трансформирует найденные каналы архива."""
    datasets: Dict[int, gdal.Dataset] = {}
    for idx, internal_path in band_map.items():
        src_ds = open_band_from_zip(zip_path, internal_path)
        warped_ds = warp_to_target(src_ds, cfg)
        src_ds = None
        datasets[idx] = warped_ds
    return datasets

def validate_dataset_grid(zip_path: Path, datasets: Dict[int, gdal.Dataset]) -> bool:
    """Проверяет, что размеры и геотрансформы всех каналов совпадают."""
    base_idx = min(datasets.keys())
    base_ds = datasets[base_idx]
    base_gt = base_ds.GetGeoTransform()
    base_w, base_h = base_ds.RasterXSize, base_ds.RasterYSize

    for i, ds in datasets.items():
        if i == base_idx:
            continue
        if ds.RasterXSize != base_w or ds.RasterYSize != base_h:
            print(
                f"[WARN] Пропуск {zip_path.name}: размеры каналов не совпадают "
                f"(канал {i}: {ds.RasterXSize}x{ds.RasterYSize}, "
                f"базовый: {base_w}x{base_h})"
            )
            return False
        if ds.GetGeoTransform() != base_gt:
            print(
                f"[WARN] Пропуск {zip_path.name}: геотрансформы каналов "
                "не совпадают даже после Warp."
            )
            return False
    return True


def read_band_arrays(
    datasets: Dict[int, gdal.Dataset],
    window: PixelWindow,
) -> Dict[int, np.ndarray]:
    """Читает рассчитанное окно для каждого канала."""
    arrays: Dict[int, np.ndarray] = {}
    for i, ds in datasets.items():
        arrays[i] = read_array_window(ds, window)
    return arrays


def calculate_archive_indices(
    zip_path: Path,
    cfg: ProcessingConfig,
    arrays: Dict[int, np.ndarray],
) -> List[ArchiveResult]:
    """Рассчитывает средние значения индексов для одного архива."""
    results: List[ArchiveResult] = []

    for first, second in cfg.index_pairs:
        if first not in arrays or second not in arrays:
            print(
                f"[WARN] Пропуск индекса ({first},{second}) в {zip_path.name}: "
                "нет соответствующих каналов"
            )
            continue

        b1 = arrays[first]
        b2 = arrays[second]
        idx_arr = compute_index_array(b1, b2)
        if idx_arr is None:
            print(
                f"[WARN] Пропуск архива {zip_path.name} для индекса ({first},{second}): "
                "в формуле denominator == 0 (None)"
            )
            continue

        mean_val = float(np.mean(idx_arr))
        date_obj = extract_date_from_name(zip_path.name, cfg.date_regex)
        if date_obj is None:
            print(
                f"[WARN] Не удалось извлечь дату из имени {zip_path.name}, "
                "используем текущее время."
            )
            date_obj = datetime.now()

        index_name = f"({cfg.band_patterns[first]} -> {cfg.band_patterns[second]})"
        results.append(
            ArchiveResult(
                date=date_obj,
                archive_name=zip_path.name,
                index_name=index_name,
                mean_value=mean_val,
            )
        )

    return results

def process_one_archive(zip_path: Path, cfg: ProcessingConfig) -> List[ArchiveResult]:
    results: List[ArchiveResult] = []

    try:
        band_map = list_jp2_paths_in_zip(zip_path, cfg.band_patterns)
    except Exception as e:
        print(f"[WARN] Не удалось прочитать содержимое {zip_path.name}: {e}")
        return results

    if len(band_map) < len(cfg.band_patterns):
        print(f"[WARN] Пропуск {zip_path.name}: не найдены все нужные jp2 в IMG_DATA")
        return results

    try:
        datasets = open_and_warp_bands(zip_path, band_map, cfg)
    except Exception as e:
        print(f"[WARN] Пропуск {zip_path.name}: ошибка открытия/трансформации band: {e}")
        return results

    if not validate_dataset_grid(zip_path, datasets):
        return results

    base_ds = datasets[min(datasets.keys())]
    window = compute_window_from_coords(base_ds, cfg)
    if window is None:
        print(f"[WARN] Пропуск {zip_path.name}: нет валидного окна обрезки")
        return results

    arrays = read_band_arrays(datasets, window)
    results.extend(calculate_archive_indices(zip_path, cfg, arrays))
    return results

def run_processing(cfg: ProcessingConfig) -> List[ArchiveResult]:
    archives = find_archives(cfg)
    if not archives:
        print("[INFO] Архивы .zip не найдены. Работа завершена.")
        return []

    print(f"[INFO] Найдено архивов: {len(archives)}")

    all_results: List[ArchiveResult] = []
    with ProcessPoolExecutor(max_workers=cfg.processes) as executor:
        future_to_zip = {
            executor.submit(process_one_archive, archive, cfg): archive
            for archive in archives
        }
        for future in as_completed(future_to_zip):
            archive = future_to_zip[future]
            try:
                archive_results = future.result()
                all_results.extend(archive_results)
            except Exception as e:
                print(f"[WARN] Ошибка при обработке {archive.name}: {e}")

    if not all_results:
        print("[INFO] Не получено ни одного результата (все архивы пропущены).")
        return []

    all_results.sort(key=lambda r: r.date)
    return all_results

def save_results_to_json(results: List[ArchiveResult], path: Path = Path("results.json")):
    data = [
        {
            "date": r.date.strftime("%Y-%m-%d"),
            "date_human": r.date.strftime("%d.%m.%y"),
            "archive": r.archive_name,
            "index": r.index_name,
            "mean": r.mean_value,
        }
        for r in results
    ]
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Сохранено {len(results)} записей в {path}")


def _plot_index_series(ax, res_list: List[ArchiveResult]):
    """Рисует точки и аппроксимацию одной серии индекса."""
    res_list = sorted(res_list, key=lambda r: r.date)

    dates_dt = [r.date for r in res_list]
    dates_num = np.array([d.toordinal() for d in dates_dt], dtype=float)
    vals = np.array([r.mean_value for r in res_list], dtype=float)

    ax.scatter(
        dates_dt,
        vals,
        color="#1f77b4",
        s=25,
        alpha=0.8,
    )

    if len(res_list) >= TREND_DEGREE + 1:
        coeffs = np.polyfit(dates_num, vals, deg=TREND_DEGREE)
        poly = np.poly1d(coeffs)
        trend_ordinals = np.linspace(dates_num.min(), dates_num.max(), TREND_SAMPLE_COUNT)
        trend_values = poly(trend_ordinals)
        trend_dates = [datetime.fromordinal(int(ordinal)) for ordinal in trend_ordinals]

        ax.plot(
            trend_dates,
            trend_values,
            color="#1f77b4",
            linestyle=":",
            linewidth=1.5,
        )


def plot_results(results: List[ArchiveResult]):
    by_index: Dict[str, List[ArchiveResult]] = {}
    for r in results:
        by_index.setdefault(r.index_name, []).append(r)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))

    for res_list in by_index.values():
        _plot_index_series(ax, res_list)

    ax.set_title("Средний Индекс NDVI", fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))

    all_vals = np.array([r.mean_value for r in results], dtype=float)
    if all_vals.size > 0:
        y_min = float(all_vals.min())
        y_max = float(all_vals.max())
        pad = (
            (y_max - y_min) * Y_PADDING_FRACTION
            if y_max > y_min
            else Y_PADDING_FLAT_SERIES
        )
        ax.set_ylim(y_min - pad, y_max + pad)

    ax.grid(True, which="major", linestyle="-", color="#dddddd", alpha=0.9)
    ax.grid(True, which="minor", linestyle=":", color="#eeeeee", alpha=0.7)
    ax.minorticks_on()

    ax.legend_.remove() if ax.get_legend() else None
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()

def main():
    cfg = ProcessingConfig(
        root_folder=Path(r"Z:\Sentinel"),
        processes=8,

        # Каналы (по именам файлов в IMG_DATA)
        band_patterns=[
            "*B04.jp2",  # index 0, RED
            "*B08.jp2",  # index 1, NIR
        ],

        # Метрические координаты окна обрезки в целевой СК (target_epsg)
        left=645000.00,
        right=645100.00,
        bottom=6550000.00,
        top=6550100.00,

        # Список индексов: пары каналов
        index_pairs=[
            IndexBandPair(first_band_index=0, second_band_index=1),  # (RED, NIR) -> ((NIR - RED) / (NIR + RED))
        ],
    )

    results = run_processing(cfg)

    if results:
        # печать в консоль
        print("\n[INFO] Итоговые средние значения:")
        for r in results:
            print(
                f"{r.date.strftime('%d.%m.%Y')} | {r.archive_name:50s} | "
                f"{r.index_name:30s} | mean={r.mean_value:.6f}"
            )

        # сохранение в JSON
        save_results_to_json(results, Path("results.json"))
        plot_results(results)

if __name__ == "__main__":
    main()
