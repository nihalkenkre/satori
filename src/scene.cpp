#include "scene.hpp"
#include "utils.hpp"

#include <cgltf.h>
#include <stb/stb_image.h>

#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>

glm::vec4 srgb_to_linear(glm::vec4 srgb)
{
	return glm::vec4(
		srgb.x <= 0.04045 ? srgb.x / 12.92 : pow(((srgb.x + 0.055) / 1.055), 2.4),
		srgb.y <= 0.04045 ? srgb.y / 12.92 : pow(((srgb.y + 0.055) / 1.055), 2.4),
		srgb.z <= 0.04045 ? srgb.z / 12.92 : pow(((srgb.z + 0.055) / 1.055), 2.4),
		srgb.w);
}

SceneScene::SceneScene(const char* path)
{
	cgltf_options options = {};
	cgltf_data* gltf = {};

	if (cgltf_parse_file(&options, path, &gltf) != cgltf_result_success ||
		cgltf_load_buffers(&options, gltf, path) != cgltf_result_success ||
		cgltf_validate(gltf) != cgltf_result_success)
	{
		std::println("Could not load GLTF from {}", path);
	}

	// Default 1 pixel white image
	mImages.push_back(
		SceneImage{
			.mPixels {glm::vec4(1,1,1,1)},
			.mWidth = 1,
			.mHeight = 1,
		}
		);

	// Default red material
	SceneMaterial default_material = {
		.mBaseColorFactor = glm::vec4(1,0,0,1),
	};
	mMaterials.push_back(
		SceneMaterial{
			.mBaseColorFactor = glm::vec4(1,0,0,1),
		}
		);

	// Default sampler
	mSamplers.push_back(
		SceneSampler{
			.mMinFilter = SceneSamplerFilterType::Linear,
			.mMagFilter = SceneSamplerFilterType::Linear,
			.mWrapModeS = SceneSamplerWrapMode::Repeat,
			.mWrapModeT = SceneSamplerWrapMode::Repeat,
		}
		);

	// Default texture
	mTextures.push_back(
		SceneTexture{}
	);

	PopulatePunctualLights(gltf);
	PopulateCameras(gltf);
	PopulateImages(gltf);
	PopulateSamplers(gltf);
	PopulateTextures(gltf);
	PopulateMats(gltf);
	PopulatePrims(gltf);

	cgltf_free(gltf);
}

SceneScene::~SceneScene()
{
}

void SceneScene::PopulatePunctualLights(const cgltf_data* gltf)
{
	for (size_t n = 0; n < gltf->nodes_count; ++n)
	{
		cgltf_node* curr_node = gltf->nodes + n;

		if (curr_node->light != nullptr)
		{
			cgltf_light* light = curr_node->light;

			glm::vec4 color = glm::make_vec4(light->color);
			color.w = 1;

			glm::mat4 xform = Utils_GetTransformForGLTFNode(curr_node);
			glm::vec3 scale;
			glm::quat quat;
			glm::vec3 position;
			glm::vec3 skew;
			glm::vec4 perspective;
			glm::decompose(xform, scale, quat, position, skew, perspective);

			auto direction = glm::toMat4(quat) * glm::vec4(0, 0, -1, 1);
			float radius = 0.001f;
			if (light->extras.data != nullptr)
			{
				radius = std::max(ParseRadiusInJson(light->extras.data), 0.001f);
			}

			float intensity = 1;
			float inner_angle = 0;
			float outer_angle = glm::pi<float>() / 4;
			size_t type = 0;

			if (light->type == cgltf_light_type_directional)
			{
				intensity = light->intensity / 683;
				type = 0;
			}
			else if (light->type == cgltf_light_type_point)
			{
				intensity = light->intensity / 54.351414f / 25;
				type = 1;
			}
			else if (light->type == cgltf_light_type_spot)
			{
				intensity = light->intensity / 54.351414f / 25;
				inner_angle = cos(light->spot_inner_cone_angle);
				outer_angle = cos(light->spot_outer_cone_angle);

				type = 2;
			}

			mLights.push_back(SceneLight{
				.mPosition = glm::vec4(position.x, position.y, position.z, 1),
				.mDirection = glm::vec4(direction.x, direction.y, direction.z, 1),
				.mIntensity = color * intensity,
				.mRadiusInnerOuterAngleType = glm::vec4(radius, inner_angle, outer_angle, type),
				});
		}
	}
}

void SceneScene::PopulateCameras(const cgltf_data* gltf)
{
	for (size_t n = 0; n < gltf->nodes_count; ++n)
	{
		cgltf_node* curr_node = gltf->nodes + n;

		if (curr_node->camera != nullptr)
		{
			glm::mat4 view_matrix = glm::inverse(Utils_GetTransformForGLTFNode(curr_node));
			glm::mat4 proj_matrix = glm::mat4(1.f);
			glm::mat4 view_proj = glm::mat4(1.f);

			cgltf_camera* camera = curr_node->camera;
			float aspect_ratio = 1.777777f;

			if (camera->type == cgltf_camera_type_perspective)
			{
				cgltf_camera_perspective persp_data = camera->data.perspective;
				aspect_ratio = persp_data.has_aspect_ratio ? persp_data.aspect_ratio : 1.777f;
				proj_matrix = glm::perspective(
					persp_data.yfov,
					aspect_ratio,
					persp_data.znear,
					persp_data.zfar
				);
				proj_matrix[1][1] *= -1;
				view_proj = proj_matrix * view_matrix;
			}
			else if (camera->type == cgltf_camera_type_orthographic)
			{
				cgltf_camera_orthographic ortho_data = camera->data.orthographic;
				aspect_ratio = ortho_data.xmag / ortho_data.ymag;
				proj_matrix = glm::ortho(
					-ortho_data.xmag / 2.f, ortho_data.xmag / 2.f,
					-ortho_data.ymag / 2.f, ortho_data.ymag / 2.f,
					ortho_data.znear,
					ortho_data.zfar
				);
				proj_matrix[1][1] *= -1;
				view_proj = proj_matrix * view_matrix;
			}

			auto view_inverse = glm::inverse(view_matrix);
			auto proj_inverse = glm::inverse(proj_matrix);

			mCameras.push_back(SceneCamera{
				.mViewProj = view_proj,
				.mViewInverse = glm::transpose(view_inverse),// transpose for multiplication in optix
				.mProjInverse = glm::transpose(proj_inverse),// transpose for multiplication in optix
				});

			mCameraNames.push_back(curr_node->name);
			mCameraAspectRatios.push_back(aspect_ratio);
		}
	}

	if (mCameras.size() == 0)
	{
		auto view_matrix = glm::lookAt(glm::vec3(10, 10, 10), glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
		auto proj_matrix = glm::perspective(glm::radians(35.f), 1.7777f, 0.001f, 1000.f);
		proj_matrix[1][1] *= -1;
		auto view_proj = proj_matrix * view_matrix;

		auto view_inverse = glm::inverse(view_matrix);
		auto proj_inverse = glm::inverse(proj_matrix);

		mCameras.push_back(SceneCamera{
			.mViewProj = view_proj,
			.mViewInverse = glm::transpose(view_inverse),// transpose for multiplication in optix
			.mProjInverse = glm::transpose(proj_inverse),// transpose for multiplication in optix
			});

		mCameraNames.push_back("Default");
	}
}

void SceneScene::PopulatePrims(const cgltf_data* gltf)
{
	for (size_t n = 0; n < gltf->nodes_count; ++n)
	{
		cgltf_node* curr_node = gltf->nodes + n;

		if (curr_node->mesh != nullptr)
		{
			cgltf_mesh* curr_mesh = curr_node->mesh;

			for (size_t p = 0; p < curr_mesh->primitives_count; ++p)
			{
				ScenePrimitive primitive = {
					.mXform = Utils_GetTransformForGLTFNode(curr_node),
				};

				cgltf_primitive* curr_prim = curr_mesh->primitives + p;

				std::vector<SceneVertex> vertices_data;
				std::vector<glm::vec4> tangents;
				std::vector<glm::vec3> normals;
				std::vector<glm::vec2> uvs_0;

				for (size_t a = 0; a < curr_prim->attributes_count; ++a)
				{
					cgltf_attribute* curr_attr = curr_prim->attributes + a;

					if (std::strcmp(curr_attr->name, "POSITION") == 0)
					{
						primitive.mPositions.resize(curr_attr->data->count);
						std::memcpy(
							primitive.mPositions.data(),
							reinterpret_cast<uint8_t*>(curr_attr->data->buffer_view->buffer->data) + curr_attr->data->buffer_view->offset + curr_attr->data->offset,
							curr_attr->data->buffer_view->size
						);
					}
					else if (std::strcmp(curr_attr->name, "TANGENT") == 0)
					{
						tangents.resize(curr_attr->data->count);
						std::memcpy(
							tangents.data(),
							reinterpret_cast<uint8_t*>(curr_attr->data->buffer_view->buffer->data) + curr_attr->data->buffer_view->offset + curr_attr->data->offset,
							curr_attr->data->buffer_view->size
						);
					}
					else if (std::strcmp(curr_attr->name, "NORMAL") == 0)
					{
						normals.resize(curr_attr->data->count);
						std::memcpy(
							normals.data(),
							reinterpret_cast<uint8_t*>(curr_attr->data->buffer_view->buffer->data) + curr_attr->data->buffer_view->offset + curr_attr->data->offset,
							curr_attr->data->buffer_view->size
						);
					}
					else if (std::strcmp(curr_attr->name, "TEXCOORD_0") == 0)
					{
						uvs_0.resize(curr_attr->data->count);
						std::memcpy(
							uvs_0.data(),
							reinterpret_cast<uint8_t*>(curr_attr->data->buffer_view->buffer->data) + curr_attr->data->buffer_view->offset + curr_attr->data->offset,
							curr_attr->data->buffer_view->size
						);
					}
				}

				if (tangents.size() == 0)
				{
					std::println("no tangents for {}", curr_node->name);
					tangents.resize(primitive.mPositions.size());
				}

				if (uvs_0.size() == 0)
				{
					std::println("no uvs_0 for {}", curr_node->name);
					uvs_0.resize(primitive.mPositions.size());
				}

				for (size_t v = 0; v < primitive.mPositions.size(); ++v)
				{
					primitive.mVertices.push_back(SceneVertex{
						.mTangent = tangents[v],
						.mNormal = glm::vec4(normals[v].x, normals[v].y, normals[v].z, 0),
						.mUV0 = glm::vec4(uvs_0[v].x, uvs_0[v].y, 0, 0),
						});
				}

				primitive.mIndices.resize(curr_prim->indices->count / 3);

				if (curr_prim->indices->component_type == cgltf_component_type_r_16u)
				{
					std::vector<uint16_t> indices_16(curr_prim->indices->count);
					std::memcpy(
						indices_16.data(),
						reinterpret_cast<uint8_t*>(curr_prim->indices->buffer_view->buffer->data) + curr_prim->indices->buffer_view->offset + curr_prim->indices->offset,
						curr_prim->indices->buffer_view->size
					);

					std::vector<uint32_t> indices_32(curr_prim->indices->count);
					std::copy(indices_16.begin(), indices_16.end(), indices_32.begin());

					std::memcpy(primitive.mIndices.data(), indices_32.data(), indices_32.size() * sizeof(uint32_t));
				}
				else if (curr_prim->indices->component_type == cgltf_component_type_r_32u)
				{
					std::vector<uint32_t> indices32(curr_prim->indices->count);
					std::memcpy(
						indices32.data(),
						reinterpret_cast<uint8_t*>(curr_prim->indices->buffer_view->buffer->data) + curr_prim->indices->buffer_view->offset + curr_prim->indices->offset,
						curr_prim->indices->buffer_view->size
					);

					std::memcpy(primitive.mIndices.data(), indices32.data(), indices32.size() * sizeof(uint32_t));
				}

				if (curr_prim->material == nullptr)
				{
					mPrimitives.push_back(primitive);
					continue;
				}

				primitive.mMaterialIndexMeshEmitterIndex.x = static_cast<unsigned int>(cgltf_material_index(gltf, curr_prim->material) + 1);
				SceneMaterial material = mMaterials.at(primitive.mMaterialIndexMeshEmitterIndex.x);

				// check if primitve is not emissive
				if (material.mEmissiveFactor.x == 0 && material.mEmissiveFactor.y == 0 && material.mEmissiveFactor.z == 0)
				{
					mPrimitives.push_back(primitive);
					continue;
				}

				// populate data required for a mesh emitter
				// get the probability of each triangle based on its area
				std::vector<float> tri_areas;
				tri_areas.reserve(primitive.mTriangles.size());

				std::vector<float> tri_probs;
				tri_probs.reserve(primitive.mTriangles.size());

				std::vector<float> tri_cdfs;
				tri_cdfs.reserve(primitive.mIndices.size());

				float prim_area = 0;

				for (const auto& triangle : primitive.mIndices)
				{
					glm::vec3 v0 = primitive.mPositions.at(triangle.x);
					glm::vec3 v1 = primitive.mPositions.at(triangle.y);
					glm::vec3 v2 = primitive.mPositions.at(triangle.z);

					glm::vec3 v2v0 = v2 - v0;
					glm::vec3 v1v0 = v1 - v0;

					float mArea = glm::length(glm::cross(v2v0, v1v0)) * 0.5f;
					tri_areas.push_back(mArea);
					prim_area += mArea;
				}

				for (const auto& tri_area : tri_areas)
				{
					tri_probs.push_back(tri_area / prim_area);
				}

				// get the cdfs for each triangle
				float total_cdf = 0;

				for (const auto& tri_prob : tri_probs)
				{
					total_cdf += tri_prob;
					tri_cdfs.push_back(total_cdf);
				}

				// Get random points for the triangles based on the above probabilities
				size_t num_random_points = static_cast<size_t>(100 * prim_area);
				primitive.mRandomPoints.reserve(num_random_points);

				for (size_t s = 0; s < num_random_points; ++s)
				{
					float random = static_cast<float>(rand()) / RAND_MAX;
					size_t index = 0;

					for (const auto& tri_cdf : tri_cdfs)
					{
						if (tri_cdf > random)
						{
							glm::uvec3 triangle = primitive.mIndices.at(index);

							float u = Halton(2, rand());
							float v = Halton(3, rand());

							if (u + v > 1)
							{
								u = 1 - u;
								v = 1 - v;
							}

							glm::vec3 bary_coords = glm::vec3(u, v, 1 - u - v);

							primitive.mRandomPoints.push_back(
								primitive.mPositions.at(triangle.x) * bary_coords.z +
								primitive.mPositions.at(triangle.y) * bary_coords.x +
								primitive.mPositions.at(triangle.z) * bary_coords.y
							);

							break;
						}

						++index;
					}
				}

				// Calculate normal for each triangle and store the triangle in the primitive
				for (const auto& tri : primitive.mIndices)
				{
					glm::vec3 v0 = primitive.mPositions.at(tri.x);
					glm::vec3 v1 = primitive.mPositions.at(tri.y);
					glm::vec3 v2 = primitive.mPositions.at(tri.z);

					glm::vec3 v2v0 = v2 - v0;
					glm::vec3 v1v0 = v1 - v0;

					float mArea = glm::length(glm::cross(v2v0, v1v0)) * 0.5f;

					glm::vec3 n0 = primitive.mVertices.at(tri.x).mNormal;
					glm::vec3 n1 = primitive.mVertices.at(tri.y).mNormal;
					glm::vec3 n2 = primitive.mVertices.at(tri.z).mNormal;

					glm::vec3 bary_coords = glm::vec3(0.333, 0.333, 0.333);
					glm::vec3 mNormal = n0 * bary_coords.z + n1 * bary_coords.x + n2 * bary_coords.y;

					primitive.mTriangles.push_back(
						SceneTriangle{
							.mNormal = mNormal,
							.mArea = mArea,
						});
				}

				primitive.mMaterialIndexMeshEmitterIndex.y = static_cast<unsigned int>(mMeshEmitterIndices.size());
				mMeshEmitterIndices.push_back(static_cast<unsigned int>(mPrimitives.size()));
				mPrimitives.push_back(primitive);
			}
		}
	}
}

void SceneScene::PopulateImages(const cgltf_data* gltf)
{
	for (size_t i = 0; i < gltf->images_count; ++i)
	{
		cgltf_image* curr_image = gltf->images + i;

		int mWidth = 0;
		int mHeight = 0;
		int channels = 0;
		uint8_t* mPixels = stbi_load_from_memory(
			reinterpret_cast<uint8_t*>(curr_image->buffer_view->buffer->data) + curr_image->buffer_view->offset,
			static_cast<int>(curr_image->buffer_view->size),
			&mWidth,
			&mHeight,
			&channels,
			4
		);

		std::vector<float> fp_pixels(mWidth * mHeight * 4);

		for (size_t p = 0; p < mWidth * mHeight * 4; ++p)
		{
			fp_pixels[p] = static_cast<float>(mPixels[p]) / static_cast<float>(255);
		}

		SceneImage image = {
			.mPixels = std::vector<glm::vec4>(mWidth * mHeight),
			.mWidth = static_cast<size_t>(mWidth),
			.mHeight = static_cast<size_t>(mHeight),
		};

		std::memcpy(image.mPixels.data(), fp_pixels.data(), fp_pixels.size() * sizeof(float));
		stbi_image_free(mPixels);

		mImages.push_back(image);
	}
}

void SceneScene::PopulateSamplers(const cgltf_data* gltf)
{
	for (size_t s = 0; s < gltf->samplers_count; ++s)
	{
		cgltf_sampler* curr_sampler = gltf->samplers + s;

		SceneSamplerWrapMode wrap_mode_s = SceneSamplerWrapMode::ClampToEdge;

		switch (curr_sampler->wrap_s)
		{
		case cgltf_wrap_mode_clamp_to_edge:
			wrap_mode_s = SceneSamplerWrapMode::ClampToEdge;
			break;

		case cgltf_wrap_mode_mirrored_repeat:
			wrap_mode_s = SceneSamplerWrapMode::MirroredRepeat;
			break;

		case cgltf_wrap_mode_repeat:
			wrap_mode_s = SceneSamplerWrapMode::Repeat;
			break;

		default:
			break;
		}

		SceneSamplerWrapMode wrap_mode_t = SceneSamplerWrapMode::ClampToEdge;

		switch (curr_sampler->wrap_t)
		{
		case cgltf_wrap_mode_clamp_to_edge:
			wrap_mode_s = SceneSamplerWrapMode::ClampToEdge;
			break;

		case cgltf_wrap_mode_mirrored_repeat:
			wrap_mode_s = SceneSamplerWrapMode::MirroredRepeat;
			break;

		case cgltf_wrap_mode_repeat:
			wrap_mode_s = SceneSamplerWrapMode::Repeat;
			break;

		default:
			break;
		}

		SceneSamplerFilterType min_filter = SceneSamplerFilterType::Nearest;

		switch (curr_sampler->min_filter)
		{
		case cgltf_filter_type_undefined:
			min_filter = SceneSamplerFilterType::Undefined;
			break;

		case cgltf_filter_type_nearest:
			min_filter = SceneSamplerFilterType::Nearest;
			break;

		case cgltf_filter_type_linear:
			min_filter = SceneSamplerFilterType::Linear;
			break;

		case cgltf_filter_type_nearest_mipmap_nearest:
			min_filter = SceneSamplerFilterType::NearestMipmapNearest;
			break;

		case cgltf_filter_type_linear_mipmap_nearest:
			min_filter = SceneSamplerFilterType::LinearMipmapNearest;
			break;

		case cgltf_filter_type_nearest_mipmap_linear:
			min_filter = SceneSamplerFilterType::NearestMipmapLinear;
			break;

		case cgltf_filter_type_linear_mipmap_linear:
			min_filter = SceneSamplerFilterType::LinearMipmapLinear;
			break;

		default:
			break;
		}

		SceneSamplerFilterType mag_filter = SceneSamplerFilterType::Nearest;

		switch (curr_sampler->min_filter)
		{
		case cgltf_filter_type_undefined:
			mag_filter = SceneSamplerFilterType::Undefined;
			break;

		case cgltf_filter_type_nearest:
			mag_filter = SceneSamplerFilterType::Nearest;
			break;

		case cgltf_filter_type_linear:
			mag_filter = SceneSamplerFilterType::Linear;
			break;

		case cgltf_filter_type_nearest_mipmap_nearest:
			mag_filter = SceneSamplerFilterType::NearestMipmapNearest;
			break;

		case cgltf_filter_type_linear_mipmap_nearest:
			mag_filter = SceneSamplerFilterType::LinearMipmapNearest;
			break;

		case cgltf_filter_type_nearest_mipmap_linear:
			mag_filter = SceneSamplerFilterType::NearestMipmapLinear;
			break;

		case cgltf_filter_type_linear_mipmap_linear:
			mag_filter = SceneSamplerFilterType::LinearMipmapLinear;
			break;

		default:
			break;
		}

		mSamplers.push_back(SceneSampler{
			.mMinFilter = min_filter,
			.mMagFilter = mag_filter,
			.mWrapModeS = wrap_mode_s,
			.mWrapModeT = wrap_mode_t
			});
	}
}

void SceneScene::PopulateTextures(const cgltf_data* gltf)
{
	for (size_t t = 0; t < gltf->textures_count; ++t)
	{
		cgltf_texture* curr_texture = gltf->textures + t;

		unsigned int sampler_index = static_cast<unsigned int>(cgltf_sampler_index(gltf, curr_texture->sampler)) + 1;
		unsigned int image_index = 0;

		if (curr_texture->image != nullptr)
		{
			image_index = static_cast<unsigned int>(cgltf_image_index(gltf, curr_texture->image)) + 1;
		}

		mTextures.push_back(SceneTexture{
			.mImageIndex = image_index,
			.mSamplerIndex = sampler_index,
			});
	}
}

void SceneScene::PopulateMats(const cgltf_data* gltf)
{
	for (size_t m = 0; m < gltf->materials_count; ++m)
	{
		cgltf_material* curr_mat = gltf->materials + m;

		unsigned int base_color_texture_index = 0;
		if (curr_mat->pbr_metallic_roughness.base_color_texture.texture != nullptr)
		{
			base_color_texture_index = static_cast<unsigned int>(cgltf_texture_index(gltf, curr_mat->pbr_metallic_roughness.base_color_texture.texture)) + 1;
		}

		unsigned int normal_texture_index = 0;
		if (curr_mat->normal_texture.texture != nullptr)
		{
			normal_texture_index = static_cast<unsigned int>(cgltf_texture_index(gltf, curr_mat->normal_texture.texture)) + 1;
		}

		unsigned int emissive_texture_index = 0;
		if (curr_mat->emissive_texture.texture != nullptr)
		{
			emissive_texture_index = static_cast<unsigned int>(cgltf_texture_index(gltf, curr_mat->emissive_texture.texture)) + 1;
		}

		unsigned int metalrough_texture_index = 0;
		if (curr_mat->pbr_metallic_roughness.metallic_roughness_texture.texture != nullptr)
		{
			metalrough_texture_index = static_cast<unsigned int>(cgltf_texture_index(gltf, curr_mat->pbr_metallic_roughness.metallic_roughness_texture.texture)) + 1;
		}

		unsigned int transmission_texture_index = 0;
		if (curr_mat->has_transmission && curr_mat->transmission.transmission_texture.texture != nullptr)
		{
			transmission_texture_index = static_cast<unsigned int>(cgltf_texture_index(gltf, curr_mat->transmission.transmission_texture.texture)) + 1;
		}

		SceneMaterial material = {
			.mBaseColorFactor = glm::make_vec4(curr_mat->pbr_metallic_roughness.base_color_factor),
			.mEmissiveFactor = glm::make_vec4(curr_mat->emissive_factor) * (curr_mat->has_emissive_strength ? curr_mat->emissive_strength.emissive_strength : 1.f),
			.mTransmissionMetalRoughFactorIOR = glm::vec4(
					curr_mat->transmission.transmission_factor,
					curr_mat->pbr_metallic_roughness.metallic_factor,
					curr_mat->pbr_metallic_roughness.roughness_factor,
					curr_mat->has_ior ? curr_mat->ior.ior : 1.5f
			),
			.mBaseColorNormalMetalRoughEmissiveTextureIndex = glm::uvec4(base_color_texture_index, normal_texture_index, metalrough_texture_index, emissive_texture_index),
			.mTransmissionTetureIndex = glm::uvec4(transmission_texture_index, 0, 0, 0),
		};

		mMaterials.push_back(material);
	}
}

float SceneScene::ParseRadiusInJson(const char* data)
{
	std::vector<char> radius_value;
	bool read_value = false;
	while (*data != '\0')
	{
		if (*data == ':')
		{
			read_value = true;
			++data;
		}

		if (*data == '}' && read_value)
		{
			radius_value.push_back(0);
			read_value = false;
		}

		if (read_value)
		{
			radius_value.push_back(*data);
		}

		++data;
	}

	return std::stof(radius_value.data());
}

float ScenePrimitive::GetProjectedArea(glm::vec3 direction)
{
	float projected_area = 0;

	for (const auto& triangle : mTriangles)
	{
		projected_area += glm::max(glm::dot(triangle.mNormal, direction), 0.f) * triangle.mArea;
	}

	return projected_area;
}
