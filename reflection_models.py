import numpy as np
import math


def _lambert_reflection(normal, light_source):
    light_vector = np.array(light_source) / np.linalg.norm(light_source)
    normal_vector = np.array(normal) / np.linalg.norm(normal)
    dot = np.dot(normal_vector, light_vector)
    intensity = max(dot, 0)

    # Добавляем минимальную яркость для видимости
    intensity = 0.1 + 0.9 * intensity
    intensity = min(intensity, 1)

    return (intensity, intensity, intensity)


def _oren_nayar_reflection(normal, light_source, viewer):
    # Нормализация векторов
    light_vector = np.array(light_source) / np.linalg.norm(light_source)
    normal_vector = np.array(normal) / np.linalg.norm(normal)
    viewer_vector = np.array(viewer) / np.linalg.norm(viewer)

    # Параметры модели Орена-Найара
    roughness = 0.8  # Коэффициент шероховатости (0-1)
    albedo = 0.7  # Альбедо поверхности

    # Углы падения и отражения
    cos_theta_i = max(0.0, min(1.0, np.dot(normal_vector, light_vector)))
    cos_theta_r = max(0.0, min(1.0, np.dot(normal_vector, viewer_vector)))

    theta_i = math.acos(cos_theta_i)
    theta_r = math.acos(cos_theta_r)

    # Проекции на плоскость, перпендикулярную нормали
    light_projection = light_vector - normal_vector * cos_theta_i
    viewer_projection = viewer_vector - normal_vector * cos_theta_r

    # Косинус разности азимутальных углов
    if np.linalg.norm(light_projection) > 1e-10 and np.linalg.norm(viewer_projection) > 1e-10:
        light_projection = light_projection / np.linalg.norm(light_projection)
        viewer_projection = viewer_projection / np.linalg.norm(viewer_projection)
        cos_phi_diff = np.dot(light_projection, viewer_projection)
        cos_phi_diff = max(-1.0, min(1.0, cos_phi_diff))
    else:
        cos_phi_diff = 0.0

    # Параметры модели
    sigma = roughness
    sigma2 = sigma * sigma

    A = 1.0 - 0.5 * (sigma2 / (sigma2 + 0.33))
    B = 0.45 * (sigma2 / (sigma2 + 0.09))

    alpha = max(theta_i, theta_r)
    beta = min(theta_i, theta_r)

    # Основная формула Орена-Найара
    term1 = albedo * cos_theta_i
    term2 = A + B * max(0.0, cos_phi_diff) * math.sin(alpha) * math.tan(beta)

    intensity = term1 * term2

    # Гарантируем минимальную видимость
    intensity = 0.1 + 0.9 * max(0.0, intensity)
    intensity = min(intensity, 1.0)

    return (intensity, intensity, intensity)


def _phong_reflection(normal, light_source, viewer):
    light_vector = np.array(light_source) / np.linalg.norm(light_source)
    normal_vector = np.array(normal) / np.linalg.norm(normal)
    viewer_vector = np.array(viewer) / np.linalg.norm(viewer)

    ambient = 0.1
    diffuse_coefficient = 0.7
    specular_coefficient = 0.2
    shininess = 32

    ambient_color = ambient

    dot_l_n = max(np.dot(light_vector, normal_vector), 0)
    diffuse_color = diffuse_coefficient * dot_l_n

    reflection_vector = 2 * normal_vector * dot_l_n - light_vector
    dot_r_v = max(np.dot(reflection_vector, viewer_vector), 0)
    specular_color = specular_coefficient * (dot_r_v ** shininess)

    intensity = ambient_color + diffuse_color + specular_color
    intensity = min(intensity, 1)

    return (intensity, intensity, intensity)


def get_color(normal, light_source, viewer, model):
    if model == 'lambert':
        return _lambert_reflection(normal, light_source)
    elif model == 'phong':
        return _phong_reflection(normal, light_source, viewer)
    elif model == 'oren-nayar':
        return _oren_nayar_reflection(normal, light_source, viewer)
    else:
        # По умолчанию используем модель Фонга
        return _phong_reflection(normal, light_source, viewer)