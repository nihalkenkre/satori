#pragma once

class SceneScene;

void optix_raytrace_rgb(
	const SceneScene* scene,
	const size_t mWidth,
	const size_t mHeight,
	const size_t camera_index,
	const size_t max_samples,
	const size_t max_bounces,
	const glm::vec4 background_color,
	const std::atomic<bool>& stop_rendering,
	glm::vec4* mPixels
);

void optix_raytrace_spectral(
	const SceneScene* scene,
	const size_t mWidth,
	const size_t mHeight,
	const size_t camera_index,
	const size_t max_samples,
	const size_t max_bounces,
	const glm::vec4 background_color,
	const std::atomic<bool>& stop_rendering,
	glm::vec4* mPixels
);