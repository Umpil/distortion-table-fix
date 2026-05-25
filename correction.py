import numpy as np
import cv2
from scipy.interpolate import interp1d
import os
from enum import Enum


class ScalingMode(Enum):
    NONE = "none"      # Без масштабирования
    HEIGHT = "height"  # Масштабирование по высоте
    WIDTH = "width"    # Масштабирование по ширине
    FULL = "full"      # Полное масштабирование


def correct_distortion(image_path: str, 
                       table_data: list, 
                       sensor_pixel_size: float, 
                       scaling_mode = ScalingMode.NONE, 
                       output_path: str = None
                       ) -> np.ndarray[np.uint8]:
    
    img_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    height, width = img_array.shape

    cx = width / 2.0
    cy = height / 2.0

    # мкм -> мм
    pixel_size_mm = sensor_pixel_size / 1000.0

    real_heights_mm = np.array([row[1] for row in table_data])
    ref_heights_mm = np.array([row[2] for row in table_data])

    # мм -> пиксели
    real_px = real_heights_mm / pixel_size_mm
    ref_px = ref_heights_mm / pixel_size_mm

    # ref -> real: для построения карты ремаппинга
    interp_ref_to_real = interp1d(ref_px, real_px, kind="linear", fill_value="extrapolate")

    # real -> ref: для расчёта коэффициента масштаба
    interp_real_to_ref = interp1d(real_px, ref_px, kind="linear", fill_value="extrapolate")

    # Коэффициент масштаба в зависимости от режима
    if scaling_mode == ScalingMode.NONE:
        scale = 1.0
    elif scaling_mode == ScalingMode.HEIGHT:
        scale = cy / float(interp_real_to_ref(cy))
    elif scaling_mode == ScalingMode.WIDTH:
        scale = cx / float(interp_real_to_ref(cx))
    elif scaling_mode == ScalingMode.FULL:
        r_corner = np.sqrt(cx ** 2 + cy ** 2)
        scale = r_corner / float(interp_real_to_ref(r_corner))

    # Сетка координат выходного изображения
    y_out, x_out = np.mgrid[0:height, 0:width]
    x_rel = x_out - cx
    y_rel = y_out - cy

    r_out = np.sqrt(x_rel ** 2 + y_rel ** 2)
    theta = np.arctan2(y_rel, x_rel)

    # Радиус в системе ортоскопического изображения
    r_ref = r_out / scale

    # Радиус в исходном изображении
    r_real = interp_ref_to_real(r_ref).astype(np.float64)

    # Обратно в декартовы координаты
    x_src = cx + r_real * np.cos(theta)
    y_src = cy + r_real * np.sin(theta)

    map_x = x_src.astype(np.float32)
    map_y = y_src.astype(np.float32)

    # Пиксели вне границ сенсора определяем нулём
    corrected = cv2.remap(img_array, map_x, map_y, cv2.INTER_LINEAR, 
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if output_path is None:
        base, ext = os.path.splitext(image_path)
        output_path = f"{base}_corrected_{scaling_mode.value}{ext}"
        print(f"Сохранено: {output_path}")

    cv2.imwrite(output_path, corrected)
    return corrected


def visualize_correction(original_path: str, results: list[tuple[ScalingMode, np.ndarray]]):
    import matplotlib.pyplot as plt
    
    mode_titles = {
        ScalingMode.NONE: "Без масштабирования",
        ScalingMode.HEIGHT: "По высоте",
        ScalingMode.WIDTH: "По ширине",
        ScalingMode.FULL: "Полное\nмасштабирование",
    }

    n = 1 + len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    axes: list[plt.Axes] # для удобства, на самом деле это numpy.ndarray

    original = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Оригинал")
    axes[0].axis("off")

    for i, (mode, corrected) in enumerate(results):
        axes[i + 1].imshow(corrected, cmap="gray")
        axes[i + 1].set_title(mode_titles.get(mode, mode.value))
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import data as dt

    SENSOR_PIXEL_SIZE = 12  # мкм
    IMAGE_PATH = "42.jpg"

    ext = os.path.splitext(IMAGE_PATH)[1].lower()

    if not os.path.exists(IMAGE_PATH):
        print("Изображение не найдено")
    else:
        results: list[tuple[ScalingMode, np.ndarray]] = []

        for mode in ScalingMode:
            corrected = correct_distortion(
                image_path=IMAGE_PATH,
                table_data=dt.table,
                sensor_pixel_size=SENSOR_PIXEL_SIZE,
                scaling_mode=mode)
            
            results.append((mode, corrected))

        visualize_correction(IMAGE_PATH, results)
