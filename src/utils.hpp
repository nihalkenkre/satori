#pragma once

struct cgltf_node;

#define SDL_CHECK(func)                                                    \
	sdl_result = func;                                                     \
	if (!sdl_result)                                                       \
	{                                                                      \
		SDL_Log("SDL ERR:%s %s %d\n", SDL_GetError(), __FILE__, __LINE__); \
	}

#define CU_CHECK(func)                                                                      \
	cuda_error = func;                                                                      \
	if (cuda_error > cudaSuccess)                                                           \
	{                                                                                       \
		SDL_Log("CUDA ERR: %s %s: %d\n", cudaGetErrorName(cuda_error), __FILE__, __LINE__); \
	}

#define OPTIX_CHECK(func)                                                                       \
	optix_result = func;                                                                        \
	if (optix_result > OPTIX_SUCCESS)                                                           \
	{                                                                                           \
		SDL_Log("OPTIX ERR: %s %s: %d\n", optixGetErrorName(optix_result), __FILE__, __LINE__); \
	}

glm::mat4 Utils_GetTransformForGLTFNode(const cgltf_node* node);
uint32_t HybridTausUINT(uint32_t rand_index, glm::uvec4* random_states);
float Halton(uint32_t base, uint32_t index);