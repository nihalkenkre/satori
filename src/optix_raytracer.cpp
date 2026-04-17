#include "optix_raytracer.hpp"

#include "events.hpp"
#include "utils.hpp"
#include "scene.hpp"

#include <optix_stubs.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <cuda_runtime.h>

#include "render.h"

struct OptixPrimitives
{
	std::vector<CUdeviceptr> mDGASOutputBuffers;
	std::vector<OptixTraversableHandle> gas_handles;
	std::vector<OptixInstance> gas_instances;
	std::vector<SBTHGRecord> hg_records;
};

struct OptixIAS
{
	CUdeviceptr mDOutputBuffer;
	OptixTraversableHandle handle;
};

class OptixScene
{
public:
	OptixScene(const SceneScene* scene, const OptixDeviceContext& optix_device_context, const OptixProgramGroup& hg_pg)
	{
		cudaError_t cuda_error = cudaSuccess;
		OptixResult optix_result = OptixResult::OPTIX_SUCCESS;

		// Create GAS handles and GAS-instance (optixInstance) and shading data, for each primitive and light
		std::vector<OptixTraversableHandle> gas_handles;
		gas_handles.reserve(scene->mPrimitives.size() + scene->mLights.size());

		std::vector<OptixInstance> gas_instances;
		gas_instances.reserve(scene->mPrimitives.size() + scene->mLights.size());

		const OptixAccelBuildOptions gas_build_options = {
			.buildFlags = OptixBuildFlags::OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,
			.operation = OptixBuildOperation::OPTIX_BUILD_OPERATION_BUILD,
		};

		for (const auto& prim : scene->mPrimitives)
		{
			CUdeviceptr d_index_buffer = 0;
			size_t index_buffer_size = prim.mIndices.size() * sizeof(glm::uvec3);
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_index_buffer), index_buffer_size));
			CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_index_buffer), prim.mIndices.data(), index_buffer_size, cudaMemcpyHostToDevice));

			CUdeviceptr d_positions_buffer = 0;
			size_t positions_buffer_size = prim.mPositions.size() * sizeof(glm::vec3);
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_positions_buffer), positions_buffer_size));
			CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_positions_buffer), prim.mPositions.data(), positions_buffer_size, cudaMemcpyHostToDevice));

			unsigned int flags = OptixGeometryFlags::OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL | OptixGeometryFlags::OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING;

			const OptixBuildInput build_input = {
				.type = OptixBuildInputType::OPTIX_BUILD_INPUT_TYPE_TRIANGLES,
				.triangleArray = {
					.vertexBuffers = &d_positions_buffer,
					.numVertices = static_cast<unsigned int>(prim.mPositions.size()),
					.vertexFormat = OptixVertexFormat::OPTIX_VERTEX_FORMAT_FLOAT3,
					.indexBuffer = d_index_buffer,
					.numIndexTriplets = static_cast<unsigned int>(prim.mIndices.size()),
					.indexFormat = OptixIndicesFormat::OPTIX_INDICES_FORMAT_UNSIGNED_INT3,
					.indexStrideInBytes = sizeof(glm::uvec3),
					.flags = &flags,
					.numSbtRecords = 1,
				},
			};

			OptixAccelBufferSizes buffer_sizes;
			OPTIX_CHECK(optixAccelComputeMemoryUsage(optix_device_context, &gas_build_options, &build_input, 1, &buffer_sizes));

			CUdeviceptr d_temp_buffer = 0;
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_temp_buffer), buffer_sizes.tempSizeInBytes));

			CUdeviceptr d_output_buffer = 0;
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_output_buffer), buffer_sizes.outputSizeInBytes));

			OptixTraversableHandle gas_handle;
			OPTIX_CHECK(optixAccelBuild(optix_device_context, 0, &gas_build_options, &build_input, 1, d_temp_buffer, buffer_sizes.tempSizeInBytes, d_output_buffer, buffer_sizes.outputSizeInBytes, &gas_handle, nullptr, 0));

			CU_CHECK(cudaStreamSynchronize(0));

			OptixInstance instance = {
				.sbtOffset = static_cast<unsigned int>(gas_instances.size()),
				.visibilityMask = MESH_MASK,
				.traversableHandle = gas_handle,
			};
			auto identity_xform = glm::identity<glm::mat4>();
			std::memcpy(instance.transform, &identity_xform, sizeof(float) * 12);

			SBTHGRecord hg_record = {
				.data = {
					.mSceneObjectIndex = static_cast<unsigned int>(mPrimitives.size())
				}
			};

			OPTIX_CHECK(optixSbtRecordPackHeader(hg_pg, &hg_record));

			mDGASOutputBuffers.push_back(d_output_buffer);
			gas_handles.push_back(gas_handle);
			gas_instances.push_back(instance);
			mHGRecords.push_back(hg_record);

			CU_CHECK(cudaFree(reinterpret_cast<void*>(d_temp_buffer)));
			CU_CHECK(cudaFree(reinterpret_cast<void*>(d_index_buffer)));
			CU_CHECK(cudaFree(reinterpret_cast<void*>(d_positions_buffer)));

			// Shading data: Vertex info, triangles info, material indices
			CUdeviceptr d_indices = 0;
			size_t d_indices_size = prim.mIndices.size() * sizeof(glm::uvec3);
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_indices), d_indices_size));
			CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_indices), prim.mIndices.data(), d_indices_size, cudaMemcpyHostToDevice));

			CUdeviceptr d_vertices = 0;
			size_t d_vertices_size = prim.mVertices.size() * sizeof(SceneVertex);
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_vertices), d_vertices_size));
			CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_vertices), prim.mVertices.data(), d_vertices_size, cudaMemcpyHostToDevice));

			CUdeviceptr d_triangles = 0;
			size_t d_triangles_size = prim.mTriangles.size() * sizeof(SceneTriangle);
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_triangles), d_triangles_size));
			CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_triangles), prim.mTriangles.data(), d_triangles_size, cudaMemcpyHostToDevice));

			CUdeviceptr d_random_points = 0;
			size_t d_random_points_size = prim.mRandomPoints.size() * sizeof(glm::vec3);
			CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_random_points), d_random_points_size));
			CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_random_points), prim.mRandomPoints.data(), d_random_points_size, cudaMemcpyHostToDevice));

			mPrimitives.push_back(OptixPrimitive{
				.mDIndices = reinterpret_cast<uint3*>(d_indices),
				.mDVertices = reinterpret_cast<OptixVertex*>(d_vertices),
				.mDTriangles = reinterpret_cast<OptixTriangle*>(d_triangles),
				.mDRandomPoints = reinterpret_cast<float3*>(d_random_points),
				.mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles = uint4(static_cast<unsigned int>(prim.mMaterialIndexMeshEmitterIndex.x), prim.mMaterialIndexMeshEmitterIndex.y, static_cast<unsigned int>(prim.mRandomPoints.size()), static_cast<unsigned int>(prim.mTriangles.size())),
				});
		}

		// create IAS from the GAS handles and GAS-instances
		CUdeviceptr d_gas_instances = 0;
		size_t gas_instances_size = gas_instances.size() * sizeof(OptixInstance);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_gas_instances), gas_instances_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_gas_instances), gas_instances.data(), gas_instances_size, cudaMemcpyHostToDevice));

		const OptixBuildInput build_input = {
			.type = OptixBuildInputType::OPTIX_BUILD_INPUT_TYPE_INSTANCES,
			.instanceArray = {
				.instances = d_gas_instances,
				.numInstances = static_cast<unsigned int>(gas_instances.size()),
			},
		};

		const OptixAccelBuildOptions build_options = {
			.buildFlags = OptixBuildFlags::OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,
			.operation = OptixBuildOperation::OPTIX_BUILD_OPERATION_BUILD
		};

		OptixAccelBufferSizes buffer_sizes;
		OPTIX_CHECK(optixAccelComputeMemoryUsage(optix_device_context, &build_options, &build_input, 1, &buffer_sizes));

		CUdeviceptr d_temp_buffer = 0;
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_temp_buffer), buffer_sizes.tempSizeInBytes));

		CUdeviceptr d_output_buffer = 0;
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_output_buffer), buffer_sizes.outputSizeInBytes));

		OptixTraversableHandle handle;
		OPTIX_CHECK(optixAccelBuild(optix_device_context, 0, &build_options, &build_input, 1, d_temp_buffer, buffer_sizes.tempSizeInBytes, d_output_buffer, buffer_sizes.outputSizeInBytes, &handle, nullptr, 0));

		CU_CHECK(cudaStreamSynchronize(0));
		CU_CHECK(cudaFree(reinterpret_cast<void*>(d_temp_buffer)));
		
		//create cuda textures. This is will take the scene textures, scene samplers and scene images, and combine them all into cuda texture object which can be copied to the GPU.
		for (const auto& texture : scene->mTextures)
		{
			SceneSampler scene_sampler = scene->mSamplers.at(texture.mSamplerIndex);
			SceneImage scene_image = scene->mImages.at(texture.mImageIndex);

			// create pixels array on device
			const cudaChannelFormatDesc channel_fmt_desc = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);

			cudaArray_t d_pixels_array;
			size_t pixels_size = scene_image.mPixels.size() * sizeof(glm::vec4);
			CU_CHECK(cudaMallocArray(&d_pixels_array, &channel_fmt_desc, scene_image.mWidth, scene_image.mHeight, cudaArrayDefault));
			CU_CHECK(cudaMemcpy2DToArray(d_pixels_array, 0, 0, scene_image.mPixels.data(), scene_image.mWidth * sizeof(glm::vec4), scene_image.mWidth * sizeof(glm::vec4), scene_image.mHeight, cudaMemcpyHostToDevice));

			// define sampler
			const cudaResourceDesc resource_desc = {
				.resType = cudaResourceTypeArray,
				.res = {
					.array = d_pixels_array,
				}
			};

			// create texture object
			const cudaTextureDesc texture_desc = {
				.addressMode = {cudaAddressModeWrap, cudaAddressModeWrap, cudaAddressModeWrap},
				.filterMode = cudaTextureFilterMode::cudaFilterModeLinear,
				.normalizedCoords = 1,
			};

			cudaTextureObject_t d_texture_object = 0;
			CU_CHECK(cudaCreateTextureObject(&d_texture_object, &resource_desc, &texture_desc, nullptr));

			mTextures.push_back(OptixTexture{
				.mDPixelsArray = d_pixels_array,
				.mDTextureObject = d_texture_object,
				});
		}

		// copy texture objects to device
		std::vector<cudaTextureObject_t> texture_objects;
		texture_objects.reserve(mTextures.size());
		for (const auto& texture : mTextures)
		{
			texture_objects.push_back(texture.mDTextureObject);
		}

		size_t texture_objects_size = texture_objects.size() * sizeof(cudaTextureObject_t);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&mDTextureObjects), texture_objects_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(mDTextureObjects), texture_objects.data(), texture_objects_size, cudaMemcpyHostToDevice));

		// copy mesh emitter indices to device
		size_t mesh_emitter_indices_size = scene->mMeshEmitterIndices.size() * sizeof(unsigned int);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&mDMeshEmitterIndices), mesh_emitter_indices_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(mDMeshEmitterIndices), scene->mMeshEmitterIndices.data(), mesh_emitter_indices_size, cudaMemcpyHostToDevice));

		mDMeshEmittersCount = static_cast<unsigned int>(scene->mMeshEmitterIndices.size());

		// copy materials to device
		size_t d_materials_size = scene->mMaterials.size() * sizeof(SceneMaterial);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&mDMaterials), d_materials_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(mDMaterials), scene->mMaterials.data(), d_materials_size, cudaMemcpyHostToDevice));

		// copy primitives to device
		size_t d_primitives_size = mPrimitives.size() * sizeof(OptixPrimitive);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&mDPrimitives), d_primitives_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(mDPrimitives), mPrimitives.data(), d_primitives_size, cudaMemcpyHostToDevice));

		// copy lights to device
		size_t d_lights_size = scene->mLights.size() * sizeof(SceneLight);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&mDLights), d_lights_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(mDLights), scene->mLights.data(), d_lights_size, cudaMemcpyHostToDevice));

		// copy cameras to device
		size_t cameras_size = scene->mCameras.size() * sizeof(SceneCamera);
		CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&mDCameras), cameras_size));
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(mDCameras), scene->mCameras.data(), cameras_size, cudaMemcpyHostToDevice));

		mDLightsCount = static_cast<unsigned int>(scene->mLights.size());

		mIas.handle = handle;
		mIas.mDOutputBuffer = d_output_buffer;
	}

	~OptixScene() noexcept
	{
		cudaError_t cuda_error = cudaSuccess;
		CU_CHECK(cudaFree(reinterpret_cast<void*>(mIas.mDOutputBuffer)));

		for (const auto& gas_output_buffer : mDGASOutputBuffers)
		{
			CU_CHECK(cudaFree(reinterpret_cast<void*>(gas_output_buffer)));
		}

		for (const auto& texture : mTextures)
		{
			CU_CHECK(cudaFreeArray(texture.mDPixelsArray));
			CU_CHECK(cudaDestroyTextureObject(texture.mDTextureObject));
		}
		CU_CHECK(cudaFree(reinterpret_cast<void*>(mDTextureObjects)));

		CU_CHECK(cudaFree(reinterpret_cast<void*>(mDLights)));
		CU_CHECK(cudaFree(reinterpret_cast<void*>(mDMaterials)));
		CU_CHECK(cudaFree(reinterpret_cast<void*>(mDCameras)));

		for (const auto& prim : mPrimitives)
		{
			CU_CHECK(cudaFree(reinterpret_cast<void*>(prim.mDIndices)));
			CU_CHECK(cudaFree(reinterpret_cast<void*>(prim.mDVertices)));
			CU_CHECK(cudaFree(reinterpret_cast<void*>(prim.mDTriangles)));
			CU_CHECK(cudaFree(reinterpret_cast<void*>(prim.mDRandomPoints)));
		}
		CU_CHECK(cudaFree(reinterpret_cast<void*>(mDPrimitives)));
	}

	CUdeviceptr mDCameras = 0;
	CUdeviceptr mDMaterials = 0;
	CUdeviceptr mDPrimitives = 0;
	CUdeviceptr mDMeshEmitterIndices = 0;
	CUdeviceptr mDTextureObjects = 0;

	CUdeviceptr mDLights = 0;

	unsigned int mDMeshEmittersCount = 0;
	unsigned int mDLightsCount = 0;

	std::vector<OptixLight> mLights;

	std::vector<OptixTexture> mTextures;
	std::vector<OptixPrimitive> mPrimitives;
	std::vector<CUdeviceptr> mDGASOutputBuffers;
	std::vector<SBTHGRecord> mHGRecords;

	OptixIAS mIas;
};

static void optix_log_cb(unsigned int level, const char* tag, const char* message, void* cbdata)
{
	SDL_Log("%d - %s: %s\n", level, tag, message);
}

std::vector<uint32_t> generate_random_states(size_t mWidth, size_t mHeight)
{
	std::vector<uint32_t> ret_vec;
	ret_vec.reserve(mWidth * mHeight * 4);

	for (size_t s = 0; s < mWidth * mHeight * 4; ++s)
	{
		int r = rand();
		while (r < 128)
		{
			r = rand();
		}

		ret_vec.push_back(r);
	}

	return ret_vec;
}

void optix_raytrace(
	const SceneScene* scene,
	const size_t mWidth,
	const size_t mHeight,
	const size_t camera_index,
	const size_t max_samples,
	const size_t max_bounces,
	const glm::vec4 background_color,
	const std::atomic<bool>& stop_rendering,
	glm::vec4* mPixels)
{
	bool sdl_result = true;
	cudaError_t cuda_error = cudaSuccess;
	OptixResult optix_result = OptixResult::OPTIX_SUCCESS;

	srand(static_cast<unsigned int>(time(nullptr)));

	// init Cuda and Optix
	CU_CHECK(cudaFree(0));
	OPTIX_CHECK(optixInit());

	const OptixDeviceContextOptions optix_context_options = {
		.logCallbackFunction = optix_log_cb,
	#ifdef _DEBUG
		.logCallbackLevel = 4,
		.validationMode = OptixDeviceContextValidationMode::OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL,
	#else
		.logCallbackLevel = 0,
		.validationMode = OptixDeviceContextValidationMode::OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF,
	#endif
	};

	// optix device context
	OptixDeviceContext optix_device_context = 0;
	OPTIX_CHECK(optixDeviceContextCreate(0, &optix_context_options, &optix_device_context));

	// optix module
	size_t module_data_size = 0;
	const char* module_data = reinterpret_cast<const char*>(SDL_LoadFile(std::string(SDL_GetBasePath()).append("render.cu.optixir").c_str(), &module_data_size));
	SDL_CHECK(module_data);

	const OptixModuleCompileOptions module_compile_options = {
		#ifdef _DEBUG
		.optLevel = OptixCompileOptimizationLevel::OPTIX_COMPILE_OPTIMIZATION_LEVEL_0,
		.debugLevel = OptixCompileDebugLevel::OPTIX_COMPILE_DEBUG_LEVEL_FULL,
		#else
		.optLevel = OptixCompileOptimizationLevel::OPTIX_COMPILE_OPTIMIZATION_LEVEL_3,
		.debugLevel = OptixCompileDebugLevel::OPTIX_COMPILE_DEBUG_LEVEL_NONE,
		#endif
	};

	const OptixPipelineCompileOptions pipeline_compile_options = {
		.traversableGraphFlags = OptixTraversableGraphFlags::OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING,
		.numPayloadValues = 7,
		.numAttributeValues = 2,
		.pipelineLaunchParamsVariableName = "params",
		.pipelineLaunchParamsSizeInBytes = sizeof(Params),
		.usesPrimitiveTypeFlags = static_cast<unsigned int>(OptixPrimitiveTypeFlags::OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE) | OptixPrimitiveTypeFlags::OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE,
	};

	OptixModule render_module = 0;
	OPTIX_CHECK(optixModuleCreate(optix_device_context, &module_compile_options, &pipeline_compile_options, module_data, module_data_size, nullptr, nullptr, &render_module));

	SDL_free((void*)(module_data));

	// optix program groups for raygen, miss and hit group programs
	const OptixBuiltinISOptions builtin_is_options = {
		.builtinISModuleType = OptixPrimitiveType::OPTIX_PRIMITIVE_TYPE_SPHERE,
	};
	OptixModule sphere_module = {};
	OPTIX_CHECK(optixBuiltinISModuleGet(optix_device_context, &module_compile_options, &pipeline_compile_options, &builtin_is_options, &sphere_module));

	const OptixProgramGroupOptions pg_options = {};

	const OptixProgramGroupDesc rg_pg_desc = {
		.kind = OptixProgramGroupKind::OPTIX_PROGRAM_GROUP_KIND_RAYGEN,
		.raygen = {
			.module = render_module,
			.entryFunctionName = "__raygen__rg",
		},
	};

	OptixProgramGroup rg_pg;
	OPTIX_CHECK(optixProgramGroupCreate(optix_device_context, &rg_pg_desc, 1, &pg_options, nullptr, nullptr, &rg_pg));

	const OptixProgramGroupDesc ms_pg_desc = {
		.kind = OptixProgramGroupKind::OPTIX_PROGRAM_GROUP_KIND_MISS,
		.miss = {
			.module = render_module,
			.entryFunctionName = "__miss__ms",
		},
	};

	OptixProgramGroup ms_pg;
	OPTIX_CHECK(optixProgramGroupCreate(optix_device_context, &ms_pg_desc, 1, &pg_options, nullptr, nullptr, &ms_pg));

	const OptixProgramGroupDesc hg_pg_desc = {
		.kind = OptixProgramGroupKind::OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
		.hitgroup = {
			.moduleCH = render_module,
			.entryFunctionNameCH = "__closesthit__ch",
			.moduleAH = render_module,
			.entryFunctionNameAH = "__anyhit__ah",
			.moduleIS = sphere_module,
		},
	};

	OptixProgramGroup hg_pg;
	OPTIX_CHECK(optixProgramGroupCreate(optix_device_context, &hg_pg_desc, 1, &pg_options, nullptr, nullptr, &hg_pg));

	auto optix_scene = OptixScene(scene, optix_device_context, hg_pg);
	CU_CHECK(cudaStreamSynchronize(0));

	const OptixPipelineLinkOptions pipeline_link_options = {
		.maxTraceDepth = 1,
	};

	// optix pipeline
	OptixProgramGroup pgs[] = { rg_pg, ms_pg, hg_pg };
	OptixPipeline pipeline;
	OPTIX_CHECK(optixPipelineCreate(optix_device_context, &pipeline_compile_options, &pipeline_link_options, pgs, _countof(pgs), nullptr, nullptr, &pipeline));

	// sbt records for raygen, miss and hit groups. Hit groups are created when the OptixScene is created a few lines above.
	SBTRGRecord rg_record = {};
	OPTIX_CHECK(optixSbtRecordPackHeader(rg_pg, &rg_record));

	size_t rg_record_size = static_cast<size_t>(sizeof(SBTRGRecord));
	CUdeviceptr d_rg_record = 0;
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_rg_record), rg_record_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_rg_record), &rg_record, rg_record_size, cudaMemcpyHostToDevice));

	SBTMSRecord ms_record = {};
	OPTIX_CHECK(optixSbtRecordPackHeader(ms_pg, &ms_record));

	size_t ms_record_size = static_cast<size_t>(sizeof(SBTMSRecord));
	CUdeviceptr d_ms_record = 0;
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ms_record), ms_record_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_ms_record), &ms_record, ms_record_size, cudaMemcpyHostToDevice));

	size_t hg_records_size = optix_scene.mHGRecords.size() * sizeof(SBTHGRecord);
	CUdeviceptr d_hg_records = 0;
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_hg_records), hg_records_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_hg_records), optix_scene.mHGRecords.data(), hg_records_size, cudaMemcpyHostToDevice));

	const OptixShaderBindingTable sbt = {
		.raygenRecord = d_rg_record,
		.missRecordBase = d_ms_record,
		.missRecordStrideInBytes = static_cast<unsigned int>(ms_record_size),
		.missRecordCount = 1,
		.hitgroupRecordBase = d_hg_records,
		.hitgroupRecordStrideInBytes = static_cast<unsigned int>(sizeof(SBTHGRecord)),
		.hitgroupRecordCount = static_cast<unsigned int>(optix_scene.mHGRecords.size()),
	};

	// allocate final render target
	CUdeviceptr d_final_pixels = 0;
	size_t pixels_size = mWidth * mHeight * sizeof(glm::vec4);
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_final_pixels), pixels_size));

	// allocate accumulation target
	CUdeviceptr d_accum_pixels = 0;
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_accum_pixels), pixels_size));
	CU_CHECK(cudaMemset(reinterpret_cast<void*>(d_accum_pixels), 0, pixels_size));

	// initial random states for each pixel, used to generate random numbers are runtime
	auto random_states = generate_random_states(mWidth, mHeight);

	CUdeviceptr d_random_states = 0;
	size_t random_states_size = mWidth * mHeight * sizeof(uint4);
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_random_states), random_states_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_random_states), reinterpret_cast<void*>(random_states.data()), random_states_size, cudaMemcpyHostToDevice));

	Params params = {
		.mDAccumPixels = reinterpret_cast<float4*>(d_accum_pixels),
		.mDFinalPixels = reinterpret_cast<float4*>(d_final_pixels),
		.mDRandomStates = reinterpret_cast<uint4*>(d_random_states),
		.mDLights = reinterpret_cast<OptixLight*>(optix_scene.mDLights),
		.mDCameras = reinterpret_cast<OptixCamera*>(optix_scene.mDCameras),
		.mDTextureObjects = reinterpret_cast<cudaTextureObject_t*>(optix_scene.mDTextureObjects),
		.mDMaterials = reinterpret_cast<OptixMaterial*>(optix_scene.mDMaterials),
		.mDPrimitives = reinterpret_cast<OptixPrimitive*>(optix_scene.mDPrimitives),
		.mDMeshEmitterIndices = reinterpret_cast<unsigned int*>(optix_scene.mDMeshEmitterIndices),
		.mIAS = optix_scene.mIas.handle,
		.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount = float4(0, static_cast<float>(camera_index), static_cast<float>(max_bounces), static_cast<float>(optix_scene.mDMeshEmittersCount)),
		.mDLightsCount = uint4(optix_scene.mDLightsCount, 0, 0, 0),
		.mBackgroundColor = float4(background_color.r, background_color.g, background_color.b, background_color.a),
	};

	CUdeviceptr d_params = 0;
	size_t params_size = sizeof(Params);
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_params), params_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_params), &params, params_size, cudaMemcpyHostToDevice));

	for (size_t s = 1; s <= max_samples; ++s)
	{
		if (stop_rendering.load())
		{
			break;
		}

		float4 params_member = params.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount;
		params_member.x = static_cast<float>(s);
		params.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount = params_member;
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_params), &params, params_size, cudaMemcpyHostToDevice));

		OPTIX_CHECK(optixLaunch(pipeline, 0, d_params, params_size, &sbt, static_cast<unsigned int>(mWidth), static_cast<unsigned int>(mHeight), 1));

		CU_CHECK(cudaStreamSynchronize(0));
		CU_CHECK(cudaMemcpy(mPixels, reinterpret_cast<void*>(d_final_pixels), pixels_size, cudaMemcpyDeviceToHost));
	}

	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_hg_records)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_rg_record)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_ms_record)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_accum_pixels)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_final_pixels)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_random_states)));

	for (size_t pg = 0; pg < _countof(pgs); ++pg)
	{
		OPTIX_CHECK(optixProgramGroupDestroy(pgs[pg]));
	}

	OPTIX_CHECK(optixPipelineDestroy(pipeline));
	OPTIX_CHECK(optixModuleDestroy(render_module));
	OPTIX_CHECK(optixDeviceContextDestroy(optix_device_context));

	SDL_CHECK(SDL_PushEvent(&events.RenderStopped));
}
