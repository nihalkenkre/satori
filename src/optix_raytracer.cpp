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
					.mSceneObjectIndex = static_cast<unsigned int>(mPrimitives.size())} };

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
			.operation = OptixBuildOperation::OPTIX_BUILD_OPERATION_BUILD };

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

		// create cuda textures. This is will take the scene textures, scene samplers and scene images, and combine them all into cuda texture object which can be copied to the GPU.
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
				} };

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

void optix_raytrace_rgb(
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
	const char* module_data = reinterpret_cast<const char*>(SDL_LoadFile(std::string(SDL_GetBasePath()).append("render_rgb.cu.optixir").c_str(), &module_data_size));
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
		.pipelineLaunchParamsSizeInBytes = sizeof(RGBParams),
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

	RGBParams params = {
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
	size_t params_size = sizeof(RGBParams);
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

std::vector<glm::vec3> get_xyz_color_functions()
{
	return std::vector<glm::vec3>	{
		glm::vec3(0.000129900000, 0.0000039170000, 0.000606100000),
			glm::vec3(0.000145847000, 0.0000043935810, 0.000680879200),
			glm::vec3(0.000163802100, 0.0000049296040, 0.000765145600),
			glm::vec3(0.000184003700, 0.0000055321360, 0.000860012400),
			glm::vec3(0.000206690200, 0.0000062082450, 0.000966592800),
			glm::vec3(0.000232100000, 0.0000069650000, 0.001086000000),
			glm::vec3(0.000260728000, 0.0000078132190, 0.001220586000),
			glm::vec3(0.000293075000, 0.0000087673360, 0.001372729000),
			glm::vec3(0.000329388000, 0.0000098398440, 0.001543579000),
			glm::vec3(0.000369914000, 0.0000110432300, 0.001734286000),
			glm::vec3(0.000414900000, 0.0000123900000, 0.001946000000),
			glm::vec3(0.000464158700, 0.0000138864100, 0.002177777000),
			glm::vec3(0.000518986000, 0.0000155572800, 0.002435809000),
			glm::vec3(0.000581854000, 0.0000174429600, 0.002731953000),
			glm::vec3(0.000655234700, 0.0000195837500, 0.003078064000),
			glm::vec3(0.000741600000, 0.0000220200000, 0.003486000000),
			glm::vec3(0.000845029600, 0.0000248396500, 0.003975227000),
			glm::vec3(0.000964526800, 0.0000280412600, 0.004540880000),
			glm::vec3(0.001094949000, 0.0000315310400, 0.005158320000),
			glm::vec3(0.001231154000, 0.0000352152100, 0.005802907000),
			glm::vec3(0.001368000000, 0.0000390000000, 0.006450001000),
			glm::vec3(0.001502050000, 0.0000428264000, 0.007083216000),
			glm::vec3(0.001642328000, 0.0000469146000, 0.007745488000),
			glm::vec3(0.001802382000, 0.0000515896000, 0.008501152000),
			glm::vec3(0.001995757000, 0.0000571764000, 0.009414544000),
			glm::vec3(0.002236000000, 0.0000640000000, 0.010549990000),
			glm::vec3(0.002535385000, 0.0000723442100, 0.011965800000),
			glm::vec3(0.002892603000, 0.0000822122400, 0.013655870000),
			glm::vec3(0.003300829000, 0.0000935081600, 0.015588050000),
			glm::vec3(0.003753236000, 0.0001061361000, 0.017730150000),
			glm::vec3(0.004243000000, 0.0001200000000, 0.020050010000),
			glm::vec3(0.004762389000, 0.0001349840000, 0.022511360000),
			glm::vec3(0.005330048000, 0.0001514920000, 0.025202880000),
			glm::vec3(0.005978712000, 0.0001702080000, 0.028279720000),
			glm::vec3(0.006741117000, 0.0001918160000, 0.031897040000),
			glm::vec3(0.007650000000, 0.0002170000000, 0.036210000000),
			glm::vec3(0.008751373000, 0.0002469067000, 0.041437710000),
			glm::vec3(0.010028880000, 0.0002812400000, 0.047503720000),
			glm::vec3(0.011421700000, 0.0003185200000, 0.054119880000),
			glm::vec3(0.012869010000, 0.0003572667000, 0.060998030000),
			glm::vec3(0.014310000000, 0.0003960000000, 0.067850010000),
			glm::vec3(0.015704430000, 0.0004337147000, 0.074486320000),
			glm::vec3(0.017147440000, 0.0004730240000, 0.081361560000),
			glm::vec3(0.018781220000, 0.0005178760000, 0.089153640000),
			glm::vec3(0.020748010000, 0.0005722187000, 0.098540480000),
			glm::vec3(0.023190000000, 0.0006400000000, 0.110200000000),
			glm::vec3(0.026207360000, 0.0007245600000, 0.124613300000),
			glm::vec3(0.029782480000, 0.0008255000000, 0.141701700000),
			glm::vec3(0.033880920000, 0.0009411600000, 0.161303500000),
			glm::vec3(0.038468240000, 0.0010698800000, 0.183256800000),
			glm::vec3(0.043510000000, 0.0012100000000, 0.207400000000),
			glm::vec3(0.048995600000, 0.0013620910000, 0.233692100000),
			glm::vec3(0.055022600000, 0.0015307520000, 0.262611400000),
			glm::vec3(0.061718800000, 0.0017203680000, 0.294774600000),
			glm::vec3(0.069212000000, 0.0019353230000, 0.330798500000),
			glm::vec3(0.077630000000, 0.0021800000000, 0.371300000000),
			glm::vec3(0.086958110000, 0.0024548000000, 0.416209100000),
			glm::vec3(0.097176720000, 0.0027640000000, 0.465464200000),
			glm::vec3(0.108406300000, 0.0031178000000, 0.519694800000),
			glm::vec3(0.120767200000, 0.0035264000000, 0.579530300000),
			glm::vec3(0.134380000000, 0.0040000000000, 0.645600000000),
			glm::vec3(0.149358200000, 0.0045462400000, 0.718483800000),
			glm::vec3(0.165395700000, 0.0051593200000, 0.796713300000),
			glm::vec3(0.181983100000, 0.0058292800000, 0.877845900000),
			glm::vec3(0.198611000000, 0.0065461600000, 0.959439000000),
			glm::vec3(0.214770000000, 0.0073000000000, 1.039050100000),
			glm::vec3(0.230186800000, 0.0080865070000, 1.115367300000),
			glm::vec3(0.244879700000, 0.0089087200000, 1.188497100000),
			glm::vec3(0.258777300000, 0.0097676800000, 1.258123300000),
			glm::vec3(0.271807900000, 0.0106644300000, 1.323929600000),
			glm::vec3(0.283900000000, 0.0116000000000, 1.385600000000),
			glm::vec3(0.294943800000, 0.0125731700000, 1.442635200000),
			glm::vec3(0.304896500000, 0.0135827200000, 1.494803500000),
			glm::vec3(0.313787300000, 0.0146296800000, 1.542190300000),
			glm::vec3(0.321645400000, 0.0157150900000, 1.584880700000),
			glm::vec3(0.328500000000, 0.0168400000000, 1.622960000000),
			glm::vec3(0.334351300000, 0.0180073600000, 1.656404800000),
			glm::vec3(0.339210100000, 0.0192144800000, 1.685295900000),
			glm::vec3(0.343121300000, 0.0204539200000, 1.709874500000),
			glm::vec3(0.346129600000, 0.0217182400000, 1.730382100000),
			glm::vec3(0.348280000000, 0.0230000000000, 1.747060000000),
			glm::vec3(0.349599900000, 0.0242946100000, 1.760044600000),
			glm::vec3(0.350147400000, 0.0256102400000, 1.769623300000),
			glm::vec3(0.350013000000, 0.0269585700000, 1.776263700000),
			glm::vec3(0.349287000000, 0.0283512500000, 1.780433400000),
			glm::vec3(0.348060000000, 0.0298000000000, 1.782600000000),
			glm::vec3(0.346373300000, 0.0313108300000, 1.782968200000),
			glm::vec3(0.344262400000, 0.0328836800000, 1.781699800000),
			glm::vec3(0.341808800000, 0.0345211200000, 1.779198200000),
			glm::vec3(0.339094100000, 0.0362257100000, 1.775867100000),
			glm::vec3(0.336200000000, 0.0380000000000, 1.772110000000),
			glm::vec3(0.333197700000, 0.0398466700000, 1.768258900000),
			glm::vec3(0.330041100000, 0.0417680000000, 1.764039000000),
			glm::vec3(0.326635700000, 0.0437660000000, 1.758943800000),
			glm::vec3(0.322886800000, 0.0458426700000, 1.752466300000),
			glm::vec3(0.318700000000, 0.0480000000000, 1.744100000000),
			glm::vec3(0.314025100000, 0.0502436800000, 1.733559500000),
			glm::vec3(0.308884000000, 0.0525730400000, 1.720858100000),
			glm::vec3(0.303290400000, 0.0549805600000, 1.705936900000),
			glm::vec3(0.297257900000, 0.0574587200000, 1.688737200000),
			glm::vec3(0.290800000000, 0.0600000000000, 1.669200000000),
			glm::vec3(0.283970100000, 0.0626019700000, 1.647528700000),
			glm::vec3(0.276721400000, 0.0652775200000, 1.623412700000),
			glm::vec3(0.268917800000, 0.0680420800000, 1.596022300000),
			glm::vec3(0.260422700000, 0.0709110900000, 1.564528000000),
			glm::vec3(0.251100000000, 0.0739000000000, 1.528100000000),
			glm::vec3(0.240847500000, 0.0770160000000, 1.486111400000),
			glm::vec3(0.229851200000, 0.0802664000000, 1.439521500000),
			glm::vec3(0.218407200000, 0.0836668000000, 1.389879900000),
			glm::vec3(0.206811500000, 0.0872328000000, 1.338736200000),
			glm::vec3(0.195360000000, 0.0909800000000, 1.287640000000),
			glm::vec3(0.184213600000, 0.0949175500000, 1.237422300000),
			glm::vec3(0.173327300000, 0.0990458400000, 1.187824300000),
			glm::vec3(0.162688100000, 0.1033674000000, 1.138761100000),
			glm::vec3(0.152283300000, 0.1078846000000, 1.090148000000),
			glm::vec3(0.142100000000, 0.1126000000000, 1.041900000000),
			glm::vec3(0.132178600000, 0.1175320000000, 0.994197600000),
			glm::vec3(0.122569600000, 0.1226744000000, 0.947347300000),
			glm::vec3(0.113275200000, 0.1279928000000, 0.901453100000),
			glm::vec3(0.104297900000, 0.1334528000000, 0.856619300000),
			glm::vec3(0.095640000000, 0.1390200000000, 0.812950100000),
			glm::vec3(0.087299550000, 0.1446764000000, 0.770517300000),
			glm::vec3(0.079308040000, 0.1504693000000, 0.729444800000),
			glm::vec3(0.071717760000, 0.1564619000000, 0.689913600000),
			glm::vec3(0.064580990000, 0.1627177000000, 0.652104900000),
			glm::vec3(0.057950010000, 0.1693000000000, 0.616200000000),
			glm::vec3(0.051862110000, 0.1762431000000, 0.582328600000),
			glm::vec3(0.046281520000, 0.1835581000000, 0.550416200000),
			glm::vec3(0.041150880000, 0.1912735000000, 0.520337600000),
			glm::vec3(0.036412830000, 0.1994180000000, 0.491967300000),
			glm::vec3(0.032010000000, 0.2080200000000, 0.465180000000),
			glm::vec3(0.027917200000, 0.2171199000000, 0.439924600000),
			glm::vec3(0.024144400000, 0.2267345000000, 0.416183600000),
			glm::vec3(0.020687000000, 0.2368571000000, 0.393882200000),
			glm::vec3(0.017540400000, 0.2474812000000, 0.372945900000),
			glm::vec3(0.014700000000, 0.2586000000000, 0.353300000000),
			glm::vec3(0.012161790000, 0.2701849000000, 0.334857800000),
			glm::vec3(0.009919960000, 0.2822939000000, 0.317552100000),
			glm::vec3(0.007967240000, 0.2950505000000, 0.301337500000),
			glm::vec3(0.006296346000, 0.3085780000000, 0.286168600000),
			glm::vec3(0.004900000000, 0.3230000000000, 0.272000000000),
			glm::vec3(0.003777173000, 0.3384021000000, 0.258817100000),
			glm::vec3(0.002945320000, 0.3546858000000, 0.246483800000),
			glm::vec3(0.002424880000, 0.3716986000000, 0.234771800000),
			glm::vec3(0.002236293000, 0.3892875000000, 0.223453300000),
			glm::vec3(0.002400000000, 0.4073000000000, 0.212300000000),
			glm::vec3(0.002925520000, 0.4256299000000, 0.201169200000),
			glm::vec3(0.003836560000, 0.4443096000000, 0.190119600000),
			glm::vec3(0.005174840000, 0.4633944000000, 0.179225400000),
			glm::vec3(0.006982080000, 0.4829395000000, 0.168560800000),
			glm::vec3(0.009300000000, 0.5030000000000, 0.158200000000),
			glm::vec3(0.012149490000, 0.5235693000000, 0.148138300000),
			glm::vec3(0.015535880000, 0.5445120000000, 0.138375800000),
			glm::vec3(0.019477520000, 0.5656900000000, 0.128994200000),
			glm::vec3(0.023992770000, 0.5869653000000, 0.120075100000),
			glm::vec3(0.029100000000, 0.6082000000000, 0.111700000000),
			glm::vec3(0.034814850000, 0.6293456000000, 0.103904800000),
			glm::vec3(0.041120160000, 0.6503068000000, 0.096667480000),
			glm::vec3(0.047985040000, 0.6708752000000, 0.089982720000),
			glm::vec3(0.055378610000, 0.6908424000000, 0.083845310000),
			glm::vec3(0.063270000000, 0.7100000000000, 0.078249990000),
			glm::vec3(0.071635010000, 0.7281852000000, 0.073208990000),
			glm::vec3(0.080462240000, 0.7454636000000, 0.068678160000),
			glm::vec3(0.089739960000, 0.7619694000000, 0.064567840000),
			glm::vec3(0.099456450000, 0.7778368000000, 0.060788350000),
			glm::vec3(0.109600000000, 0.7932000000000, 0.057250010000),
			glm::vec3(0.120167400000, 0.8081104000000, 0.053904350000),
			glm::vec3(0.131114500000, 0.8224962000000, 0.050746640000),
			glm::vec3(0.142367900000, 0.8363068000000, 0.047752760000),
			glm::vec3(0.153854200000, 0.8494916000000, 0.044898590000),
			glm::vec3(0.165500000000, 0.8620000000000, 0.042160000000),
			glm::vec3(0.177257100000, 0.8738108000000, 0.039507280000),
			glm::vec3(0.189140000000, 0.8849624000000, 0.036935640000),
			glm::vec3(0.201169400000, 0.8954936000000, 0.034458360000),
			glm::vec3(0.213365800000, 0.9054432000000, 0.032088720000),
			glm::vec3(0.225749900000, 0.9148501000000, 0.029840000000),
			glm::vec3(0.238320900000, 0.9237348000000, 0.027711810000),
			glm::vec3(0.251066800000, 0.9320924000000, 0.025694440000),
			glm::vec3(0.263992200000, 0.9399226000000, 0.023787160000),
			glm::vec3(0.277101700000, 0.9472252000000, 0.021989250000),
			glm::vec3(0.290400000000, 0.9540000000000, 0.020300000000),
			glm::vec3(0.303891200000, 0.9602561000000, 0.018718050000),
			glm::vec3(0.317572600000, 0.9660074000000, 0.017240360000),
			glm::vec3(0.331438400000, 0.9712606000000, 0.015863640000),
			glm::vec3(0.345482800000, 0.9760225000000, 0.014584610000),
			glm::vec3(0.359700000000, 0.9803000000000, 0.013400000000),
			glm::vec3(0.374083900000, 0.9840924000000, 0.012307230000),
			glm::vec3(0.388639600000, 0.9874182000000, 0.011301880000),
			glm::vec3(0.403378400000, 0.9903128000000, 0.010377920000),
			glm::vec3(0.418311500000, 0.9928116000000, 0.009529306000),
			glm::vec3(0.433449900000, 0.9949501000000, 0.008749999000),
			glm::vec3(0.448795300000, 0.9967108000000, 0.008035200000),
			glm::vec3(0.464336000000, 0.9980983000000, 0.007381600000),
			glm::vec3(0.480064000000, 0.9991120000000, 0.006785400000),
			glm::vec3(0.495971300000, 0.9997482000000, 0.006242800000),
			glm::vec3(0.512050100000, 1.0000000000000, 0.005749999000),
			glm::vec3(0.528295900000, 0.9998567000000, 0.005303600000),
			glm::vec3(0.544691600000, 0.9993046000000, 0.004899800000),
			glm::vec3(0.561209400000, 0.9983255000000, 0.004534200000),
			glm::vec3(0.577821500000, 0.9968987000000, 0.004202400000),
			glm::vec3(0.594500000000, 0.9950000000000, 0.003900000000),
			glm::vec3(0.611220900000, 0.9926005000000, 0.003623200000),
			glm::vec3(0.627975800000, 0.9897426000000, 0.003370600000),
			glm::vec3(0.644760200000, 0.9864444000000, 0.003141400000),
			glm::vec3(0.661569700000, 0.9827241000000, 0.002934800000),
			glm::vec3(0.678400000000, 0.9786000000000, 0.002749999000),
			glm::vec3(0.695239200000, 0.9740837000000, 0.002585200000),
			glm::vec3(0.712058600000, 0.9691712000000, 0.002438600000),
			glm::vec3(0.728828400000, 0.9638568000000, 0.002309400000),
			glm::vec3(0.745518800000, 0.9581349000000, 0.002196800000),
			glm::vec3(0.762100000000, 0.9520000000000, 0.002100000000),
			glm::vec3(0.778543200000, 0.9454504000000, 0.002017733000),
			glm::vec3(0.794825600000, 0.9384992000000, 0.001948200000),
			glm::vec3(0.810926400000, 0.9311628000000, 0.001889800000),
			glm::vec3(0.826824800000, 0.9234576000000, 0.001840933000),
			glm::vec3(0.842500000000, 0.9154000000000, 0.001800000000),
			glm::vec3(0.857932500000, 0.9070064000000, 0.001766267000),
			glm::vec3(0.873081600000, 0.8982772000000, 0.001737800000),
			glm::vec3(0.887894400000, 0.8892048000000, 0.001711200000),
			glm::vec3(0.902318100000, 0.8797816000000, 0.001683067000),
			glm::vec3(0.916300000000, 0.8700000000000, 0.001650001000),
			glm::vec3(0.929799500000, 0.8598613000000, 0.001610133000),
			glm::vec3(0.942798400000, 0.8493920000000, 0.001564400000),
			glm::vec3(0.955277600000, 0.8386220000000, 0.001513600000),
			glm::vec3(0.967217900000, 0.8275813000000, 0.001458533000),
			glm::vec3(0.978600000000, 0.8163000000000, 0.001400000000),
			glm::vec3(0.989385600000, 0.8047947000000, 0.001336667000),
			glm::vec3(0.999548800000, 0.7930820000000, 0.001270000000),
			glm::vec3(1.009089200000, 0.7811920000000, 0.001205000000),
			glm::vec3(1.018006400000, 0.7691547000000, 0.001146667000),
			glm::vec3(1.026300000000, 0.7570000000000, 0.001100000000),
			glm::vec3(1.033982700000, 0.7447541000000, 0.001068800000),
			glm::vec3(1.040986000000, 0.7324224000000, 0.001049400000),
			glm::vec3(1.047188000000, 0.7200036000000, 0.001035600000),
			glm::vec3(1.052466700000, 0.7074965000000, 0.001021200000),
			glm::vec3(1.056700000000, 0.6949000000000, 0.001000000000),
			glm::vec3(1.059794400000, 0.6822192000000, 0.000968640000),
			glm::vec3(1.061799200000, 0.6694716000000, 0.000929920000),
			glm::vec3(1.062806800000, 0.6566744000000, 0.000886880000),
			glm::vec3(1.062909600000, 0.6438448000000, 0.000842560000),
			glm::vec3(1.062200000000, 0.6310000000000, 0.000800000000),
			glm::vec3(1.060735200000, 0.6181555000000, 0.000760960000),
			glm::vec3(1.058443600000, 0.6053144000000, 0.000723680000),
			glm::vec3(1.055224400000, 0.5924756000000, 0.000685920000),
			glm::vec3(1.050976800000, 0.5796379000000, 0.000645440000),
			glm::vec3(1.045600000000, 0.5668000000000, 0.000600000000),
			glm::vec3(1.039036900000, 0.5539611000000, 0.000547866700),
			glm::vec3(1.031360800000, 0.5411372000000, 0.000491600000),
			glm::vec3(1.022666200000, 0.5283528000000, 0.000435400000),
			glm::vec3(1.013047700000, 0.5156323000000, 0.000383466700),
			glm::vec3(1.002600000000, 0.5030000000000, 0.000340000000),
			glm::vec3(0.991367500000, 0.4904688000000, 0.000307253300),
			glm::vec3(0.979331400000, 0.4780304000000, 0.000283160000),
			glm::vec3(0.966491600000, 0.4656776000000, 0.000265440000),
			glm::vec3(0.952847900000, 0.4534032000000, 0.000251813300),
			glm::vec3(0.938400000000, 0.4412000000000, 0.000240000000),
			glm::vec3(0.923194000000, 0.4290800000000, 0.000229546700),
			glm::vec3(0.907244000000, 0.4170360000000, 0.000220640000),
			glm::vec3(0.890502000000, 0.4050320000000, 0.000211960000),
			glm::vec3(0.872920000000, 0.3930320000000, 0.000202186700),
			glm::vec3(0.854449900000, 0.3810000000000, 0.000190000000),
			glm::vec3(0.835084000000, 0.3689184000000, 0.000174213300),
			glm::vec3(0.814946000000, 0.3568272000000, 0.000155640000),
			glm::vec3(0.794186000000, 0.3447768000000, 0.000135960000),
			glm::vec3(0.772954000000, 0.3328176000000, 0.000116853300),
			glm::vec3(0.751400000000, 0.3210000000000, 0.000100000000),
			glm::vec3(0.729583600000, 0.3093381000000, 0.000086133330),
			glm::vec3(0.707588800000, 0.2978504000000, 0.000074600000),
			glm::vec3(0.685602200000, 0.2865936000000, 0.000065000000),
			glm::vec3(0.663810400000, 0.2756245000000, 0.000056933330),
			glm::vec3(0.642400000000, 0.2650000000000, 0.000049999990),
			glm::vec3(0.621514900000, 0.2547632000000, 0.000044160000),
			glm::vec3(0.601113800000, 0.2448896000000, 0.000039480000),
			glm::vec3(0.581105200000, 0.2353344000000, 0.000035720000),
			glm::vec3(0.561397700000, 0.2260528000000, 0.000032640000),
			glm::vec3(0.541900000000, 0.2170000000000, 0.000030000000),
			glm::vec3(0.522599500000, 0.2081616000000, 0.000027653330),
			glm::vec3(0.503546400000, 0.1995488000000, 0.000025560000),
			glm::vec3(0.484743600000, 0.1911552000000, 0.000023640000),
			glm::vec3(0.466193900000, 0.1829744000000, 0.000021813330),
			glm::vec3(0.447900000000, 0.1750000000000, 0.000020000000),
			glm::vec3(0.429861300000, 0.1672235000000, 0.000018133330),
			glm::vec3(0.412098000000, 0.1596464000000, 0.000016200000),
			glm::vec3(0.394644000000, 0.1522776000000, 0.000014200000),
			glm::vec3(0.377533300000, 0.1451259000000, 0.000012133330),
			glm::vec3(0.360800000000, 0.1382000000000, 0.000010000000),
			glm::vec3(0.344456300000, 0.1315003000000, 0.000007733333),
			glm::vec3(0.328516800000, 0.1250248000000, 0.000005400000),
			glm::vec3(0.313019200000, 0.1187792000000, 0.000003200000),
			glm::vec3(0.298001100000, 0.1127691000000, 0.000001333333),
			glm::vec3(0.283500000000, 0.1070000000000, 0.000000000000),
			glm::vec3(0.269544800000, 0.1014762000000, 0.000000000000),
			glm::vec3(0.256118400000, 0.0961886400000, 0.000000000000),
			glm::vec3(0.243189600000, 0.0911229600000, 0.000000000000),
			glm::vec3(0.230727200000, 0.0862648500000, 0.000000000000),
			glm::vec3(0.218700000000, 0.0816000000000, 0.000000000000),
			glm::vec3(0.207097100000, 0.0771206400000, 0.000000000000),
			glm::vec3(0.195923200000, 0.0728255200000, 0.000000000000),
			glm::vec3(0.185170800000, 0.0687100800000, 0.000000000000),
			glm::vec3(0.174832300000, 0.0647697600000, 0.000000000000),
			glm::vec3(0.164900000000, 0.0610000000000, 0.000000000000),
			glm::vec3(0.155366700000, 0.0573962100000, 0.000000000000),
			glm::vec3(0.146230000000, 0.0539550400000, 0.000000000000),
			glm::vec3(0.137490000000, 0.0506737600000, 0.000000000000),
			glm::vec3(0.129146700000, 0.0475496500000, 0.000000000000),
			glm::vec3(0.121200000000, 0.0445800000000, 0.000000000000),
			glm::vec3(0.113639700000, 0.0417587200000, 0.000000000000),
			glm::vec3(0.106465000000, 0.0390849600000, 0.000000000000),
			glm::vec3(0.099690440000, 0.0365638400000, 0.000000000000),
			glm::vec3(0.093330610000, 0.0342004800000, 0.000000000000),
			glm::vec3(0.087400000000, 0.0320000000000, 0.000000000000),
			glm::vec3(0.081900960000, 0.0299626100000, 0.000000000000),
			glm::vec3(0.076804280000, 0.0280766400000, 0.000000000000),
			glm::vec3(0.072077120000, 0.0263293600000, 0.000000000000),
			glm::vec3(0.067686640000, 0.0247080500000, 0.000000000000),
			glm::vec3(0.063600000000, 0.0232000000000, 0.000000000000),
			glm::vec3(0.059806850000, 0.0218007700000, 0.000000000000),
			glm::vec3(0.056282160000, 0.0205011200000, 0.000000000000),
			glm::vec3(0.052971040000, 0.0192810800000, 0.000000000000),
			glm::vec3(0.049818610000, 0.0181206900000, 0.000000000000),
			glm::vec3(0.046770000000, 0.0170000000000, 0.000000000000),
			glm::vec3(0.043784050000, 0.0159037900000, 0.000000000000),
			glm::vec3(0.040875360000, 0.0148371800000, 0.000000000000),
			glm::vec3(0.038072640000, 0.0138106800000, 0.000000000000),
			glm::vec3(0.035404610000, 0.0128347800000, 0.000000000000),
			glm::vec3(0.032900000000, 0.0119200000000, 0.000000000000),
			glm::vec3(0.030564190000, 0.0110683100000, 0.000000000000),
			glm::vec3(0.028380560000, 0.0102733900000, 0.000000000000),
			glm::vec3(0.026344840000, 0.0095333110000, 0.000000000000),
			glm::vec3(0.024452750000, 0.0088461570000, 0.000000000000),
			glm::vec3(0.022700000000, 0.0082100000000, 0.000000000000),
			glm::vec3(0.021084290000, 0.0076237810000, 0.000000000000),
			glm::vec3(0.019599880000, 0.0070854240000, 0.000000000000),
			glm::vec3(0.018237320000, 0.0065914760000, 0.000000000000),
			glm::vec3(0.016987170000, 0.0061384850000, 0.000000000000),
			glm::vec3(0.015840000000, 0.0057230000000, 0.000000000000),
			glm::vec3(0.014790640000, 0.0053430590000, 0.000000000000),
			glm::vec3(0.013831320000, 0.0049957960000, 0.000000000000),
			glm::vec3(0.012948680000, 0.0046764040000, 0.000000000000),
			glm::vec3(0.012129200000, 0.0043800750000, 0.000000000000),
			glm::vec3(0.011359160000, 0.0041020000000, 0.000000000000),
			glm::vec3(0.010629350000, 0.0038384530000, 0.000000000000),
			glm::vec3(0.009938846000, 0.0035890990000, 0.000000000000),
			glm::vec3(0.009288422000, 0.0033542190000, 0.000000000000),
			glm::vec3(0.008678854000, 0.0031340930000, 0.000000000000),
			glm::vec3(0.008110916000, 0.0029290000000, 0.000000000000),
			glm::vec3(0.007582388000, 0.0027381390000, 0.000000000000),
			glm::vec3(0.007088746000, 0.0025598760000, 0.000000000000),
			glm::vec3(0.006627313000, 0.0023932440000, 0.000000000000),
			glm::vec3(0.006195408000, 0.0022372750000, 0.000000000000),
			glm::vec3(0.005790346000, 0.0020910000000, 0.000000000000),
			glm::vec3(0.005409826000, 0.0019535870000, 0.000000000000),
			glm::vec3(0.005052583000, 0.0018245800000, 0.000000000000),
			glm::vec3(0.004717512000, 0.0017035800000, 0.000000000000),
			glm::vec3(0.004403507000, 0.0015901870000, 0.000000000000),
			glm::vec3(0.004109457000, 0.0014840000000, 0.000000000000),
			glm::vec3(0.003833913000, 0.0013844960000, 0.000000000000),
			glm::vec3(0.003575748000, 0.0012912680000, 0.000000000000),
			glm::vec3(0.003334342000, 0.0012040920000, 0.000000000000),
			glm::vec3(0.003109075000, 0.0011227440000, 0.000000000000),
			glm::vec3(0.002899327000, 0.0010470000000, 0.000000000000),
			glm::vec3(0.002704348000, 0.0009765896000, 0.000000000000),
			glm::vec3(0.002523020000, 0.0009111088000, 0.000000000000),
			glm::vec3(0.002354168000, 0.0008501332000, 0.000000000000),
			glm::vec3(0.002196616000, 0.0007932384000, 0.000000000000),
			glm::vec3(0.002049190000, 0.0007400000000, 0.000000000000),
			glm::vec3(0.001910960000, 0.0006900827000, 0.000000000000),
			glm::vec3(0.001781438000, 0.0006433100000, 0.000000000000),
			glm::vec3(0.001660110000, 0.0005994960000, 0.000000000000),
			glm::vec3(0.001546459000, 0.0005584547000, 0.000000000000),
			glm::vec3(0.001439971000, 0.0005200000000, 0.000000000000),
			glm::vec3(0.001340042000, 0.0004839136000, 0.000000000000),
			glm::vec3(0.001246275000, 0.0004500528000, 0.000000000000),
			glm::vec3(0.001158471000, 0.0004183452000, 0.000000000000),
			glm::vec3(0.001076430000, 0.0003887184000, 0.000000000000),
			glm::vec3(0.000999949300, 0.0003611000000, 0.000000000000),
			glm::vec3(0.000928735800, 0.0003353835000, 0.000000000000),
			glm::vec3(0.000862433200, 0.0003114404000, 0.000000000000),
			glm::vec3(0.000800750300, 0.0002891656000, 0.000000000000),
			glm::vec3(0.000743396000, 0.0002684539000, 0.000000000000),
			glm::vec3(0.000690078600, 0.0002492000000, 0.000000000000),
			glm::vec3(0.000640515600, 0.0002313019000, 0.000000000000),
			glm::vec3(0.000594502100, 0.0002146856000, 0.000000000000),
			glm::vec3(0.000551864600, 0.0001992884000, 0.000000000000),
			glm::vec3(0.000512429000, 0.0001850475000, 0.000000000000),
			glm::vec3(0.000476021300, 0.0001719000000, 0.000000000000),
			glm::vec3(0.000442453600, 0.0001597781000, 0.000000000000),
			glm::vec3(0.000411511700, 0.0001486044000, 0.000000000000),
			glm::vec3(0.000382981400, 0.0001383016000, 0.000000000000),
			glm::vec3(0.000356649100, 0.0001287925000, 0.000000000000),
			glm::vec3(0.000332301100, 0.0001200000000, 0.000000000000),
			glm::vec3(0.000309758600, 0.0001118595000, 0.000000000000),
			glm::vec3(0.000288887100, 0.0001043224000, 0.000000000000),
			glm::vec3(0.000269539400, 0.0000973356000, 0.000000000000),
			glm::vec3(0.000251568200, 0.0000908458700, 0.000000000000),
			glm::vec3(0.000234826100, 0.0000848000000, 0.000000000000),
			glm::vec3(0.000219171000, 0.0000791466700, 0.000000000000),
			glm::vec3(0.000204525800, 0.0000738580000, 0.000000000000),
			glm::vec3(0.000190840500, 0.0000689160000, 0.000000000000),
			glm::vec3(0.000178065400, 0.0000643026700, 0.000000000000),
			glm::vec3(0.000166150500, 0.0000600000000, 0.000000000000),
			glm::vec3(0.000155023600, 0.0000559818700, 0.000000000000),
			glm::vec3(0.000144621900, 0.0000522256000, 0.000000000000),
			glm::vec3(0.000134909800, 0.0000487184000, 0.000000000000),
			glm::vec3(0.000125852000, 0.0000454474700, 0.000000000000),
			glm::vec3(0.000117413000, 0.0000424000000, 0.000000000000),
			glm::vec3(0.000109551500, 0.0000395610400, 0.000000000000),
			glm::vec3(0.000102224500, 0.0000369151200, 0.000000000000),
			glm::vec3(0.000095394450, 0.0000344486800, 0.000000000000),
			glm::vec3(0.000089023900, 0.0000321481600, 0.000000000000),
			glm::vec3(0.000083075270, 0.0000300000000, 0.000000000000),
			glm::vec3(0.000077512690, 0.0000279912500, 0.000000000000),
			glm::vec3(0.000072313040, 0.0000261135600, 0.000000000000),
			glm::vec3(0.000067457780, 0.0000243602400, 0.000000000000),
			glm::vec3(0.000062928440, 0.0000227246100, 0.000000000000),
			glm::vec3(0.000058706520, 0.0000212000000, 0.000000000000),
			glm::vec3(0.000054770280, 0.0000197785500, 0.000000000000),
			glm::vec3(0.000051099180, 0.0000184528500, 0.000000000000),
			glm::vec3(0.000047676540, 0.0000172168700, 0.000000000000),
			glm::vec3(0.000044485670, 0.0000160645900, 0.000000000000),
			glm::vec3(0.000041509940, 0.0000149900000, 0.000000000000),
			glm::vec3(0.000038733240, 0.0000139872800, 0.000000000000),
			glm::vec3(0.000036142030, 0.0000130515500, 0.000000000000),
			glm::vec3(0.000033723520, 0.0000121781800, 0.000000000000),
			glm::vec3(0.000031464870, 0.0000113625400, 0.000000000000),
			glm::vec3(0.000029353260, 0.0000106000000, 0.000000000000),
			glm::vec3(0.000027375730, 0.0000098858770, 0.000000000000),
			glm::vec3(0.000025524330, 0.0000092173040, 0.000000000000),
			glm::vec3(0.000023793760, 0.0000085923620, 0.000000000000),
			glm::vec3(0.000022178700, 0.0000080091330, 0.000000000000),
			glm::vec3(0.000020673830, 0.0000074657000, 0.000000000000),
			glm::vec3(0.000019272260, 0.0000069595670, 0.000000000000),
			glm::vec3(0.000017966400, 0.0000064879950, 0.000000000000),
			glm::vec3(0.000016749910, 0.0000060486990, 0.000000000000),
			glm::vec3(0.000015616480, 0.0000056393960, 0.000000000000),
			glm::vec3(0.000014559770, 0.0000052578000, 0.000000000000),
			glm::vec3(0.000013573870, 0.0000049017710, 0.000000000000),
			glm::vec3(0.000012654360, 0.0000045697200, 0.000000000000),
			glm::vec3(0.000011797230, 0.0000042601940, 0.000000000000),
			glm::vec3(0.000010998440, 0.0000039717390, 0.000000000000),
			glm::vec3(0.000010253980, 0.0000037029000, 0.000000000000),
			glm::vec3(0.000009559646, 0.0000034521630, 0.000000000000),
			glm::vec3(0.000008912044, 0.0000032183020, 0.000000000000),
			glm::vec3(0.000008308358, 0.0000030003000, 0.000000000000),
			glm::vec3(0.000007745769, 0.0000027971390, 0.000000000000),
			glm::vec3(0.000007221456, 0.0000026078000, 0.000000000000),
			glm::vec3(0.000006732475, 0.0000024312200, 0.000000000000),
			glm::vec3(0.000006276423, 0.0000022665310, 0.000000000000),
			glm::vec3(0.000005851304, 0.0000021130130, 0.000000000000),
			glm::vec3(0.000005455118, 0.0000019699430, 0.000000000000),
			glm::vec3(0.000005085868, 0.0000018366000, 0.000000000000),
			glm::vec3(0.000004741466, 0.0000017122300, 0.000000000000),
			glm::vec3(0.000004420236, 0.0000015962280, 0.000000000000),
			glm::vec3(0.000004120783, 0.0000014880900, 0.000000000000),
			glm::vec3(0.000003841716, 0.0000013873140, 0.000000000000),
			glm::vec3(0.000003581652, 0.0000012934000, 0.000000000000),
			glm::vec3(0.000003339127, 0.0000012058200, 0.000000000000),
			glm::vec3(0.000003112949, 0.0000011241430, 0.000000000000),
			glm::vec3(0.000002902121, 0.0000010480090, 0.000000000000),
			glm::vec3(0.000002705645, 0.0000009770578, 0.000000000000),
			glm::vec3(0.000002522525, 0.0000009109300, 0.000000000000),
			glm::vec3(0.000002351726, 0.0000008492513, 0.000000000000),
			glm::vec3(0.000002192415, 0.0000007917212, 0.000000000000),
			glm::vec3(0.000002043902, 0.0000007380904, 0.000000000000),
			glm::vec3(0.000001905497, 0.0000006881098, 0.000000000000),
			glm::vec3(0.000001776509, 0.0000006415300, 0.000000000000),
			glm::vec3(0.000001656215, 0.0000005980895, 0.000000000000),
			glm::vec3(0.000001544022, 0.0000005575746, 0.000000000000),
			glm::vec3(0.000001439440, 0.0000005198080, 0.000000000000),
			glm::vec3(0.000001341977, 0.0000004846123, 0.000000000000),
			glm::vec3(0.000001251141, 0.0000004518100, 0.000000000000),
	};
}

std::vector<float> get_illum_a()
{
	return std::vector<float>{
		0.930483f,
			0.967643f,
			1.00597f,
			1.04549f,
			1.08623f,
			1.12821f,
			1.17147f,
			1.21602f,
			1.26188f,
			1.3091f,
			1.35769f,
			1.40768f,
			1.4591f,
			1.51198f,
			1.56633f,
			1.62219f,
			1.67959f,
			1.73855f,
			1.7991f,
			1.86127f,
			1.92508f,
			1.99057f,
			2.05776f,
			2.12667f,
			2.19734f,
			2.2698f,
			2.34406f,
			2.42017f,
			2.49814f,
			2.57801f,
			2.65981f,
			2.74355f,
			2.82928f,
			2.91701f,
			3.00678f,
			3.09861f,
			3.19253f,
			3.28857f,
			3.38676f,
			3.48712f,
			3.58968f,
			3.69447f,
			3.80152f,
			3.91085f,
			4.0225f,
			4.13648f,
			4.25282f,
			4.37156f,
			4.49272f,
			4.61631f,
			4.74238f,
			4.87095f,
			5.00204f,
			5.13568f,
			5.27189f,
			5.4107f,
			5.55213f,
			5.69622f,
			5.84298f,
			5.99244f,
			6.14462f,
			6.29955f,
			6.45724f,
			6.61774f,
			6.78105f,
			6.9472f,
			7.11621f,
			7.28811f,
			7.46292f,
			7.64066f,
			7.82135f,
			8.00501f,
			8.19167f,
			8.38134f,
			8.57404f,
			8.7698f,
			8.96864f,
			9.17056f,
			9.37561f,
			9.58378f,
			9.7951f,
			10.0096f,
			10.2273f,
			10.4481f,
			10.6722f,
			10.8996f,
			11.1302f,
			11.364f,
			11.6012f,
			11.8416f,
			12.0853f,
			12.3324f,
			12.5828f,
			12.8366f,
			13.0938f,
			13.3543f,
			13.6182f,
			13.8855f,
			14.1563f,
			14.4304f,
			14.708f,
			14.9891f,
			15.2736f,
			15.5616f,
			15.853f,
			16.148f,
			16.4464f,
			16.7484f,
			17.0538f,
			17.3628f,
			17.6753f,
			17.9913f,
			18.3108f,
			18.6339f,
			18.9605f,
			19.2907f,
			19.6244f,
			19.9617f,
			20.3026f,
			20.647f,
			20.995f,
			21.3465f,
			21.7016f,
			22.0603f,
			22.4225f,
			22.7883f,
			23.1577f,
			23.5307f,
			23.9072f,
			24.2873f,
			24.6709f,
			25.0581f,
			25.4489f,
			25.8432f,
			26.2411f,
			26.6425f,
			27.0475f,
			27.456f,
			27.8681f,
			28.2836f,
			28.7027f,
			29.1253f,
			29.5515f,
			29.9811f,
			30.4142f,
			30.8508f,
			31.2909f,
			31.7345f,
			32.1815f,
			32.632f,
			33.0859f,
			33.5432f,
			34.004f,
			34.4682f,
			34.9358f,
			35.4068f,
			35.8811f,
			36.3588f,
			36.8399f,
			37.3243f,
			37.8121f,
			38.3031f,
			38.7975f,
			39.2951f,
			39.796f,
			40.3002f,
			40.8076f,
			41.3182f,
			41.832f,
			42.3491f,
			42.8693f,
			43.3926f,
			43.9192f,
			44.4488f,
			44.9816f,
			45.5174f,
			46.0563f,
			46.5983f,
			47.1433f,
			47.6913f,
			48.2423f,
			48.7963f,
			49.3533f,
			49.9132f,
			50.476f,
			51.0418f,
			51.6104f,
			52.1818f,
			52.7561f,
			53.3332f,
			53.9132f,
			54.4958f,
			55.0813f,
			55.6694f,
			56.2603f,
			56.8539f,
			57.4501f,
			58.0489f,
			58.6504f,
			59.2545f,
			59.8611f,
			60.4703f,
			61.082f,
			61.6962f,
			62.3128f,
			62.932f,
			63.5535f,
			64.1775f,
			64.8038f,
			65.4325f,
			66.0635f,
			66.6968f,
			67.3324f,
			67.9702f,
			68.6102f,
			69.2525f,
			69.8969f,
			70.5435f,
			71.1922f,
			71.843f,
			72.4959f,
			73.1508f,
			73.8077f,
			74.4666f,
			75.1275f,
			75.7903f,
			76.4551f,
			77.1217f,
			77.7902f,
			78.4605f,
			79.1326f,
			79.8065f,
			80.4821f,
			81.1595f,
			81.8386f,
			82.5193f,
			83.2017f,
			83.8856f,
			84.5712f,
			85.2584f,
			85.947f,
			86.6372f,
			87.3288f,
			88.0219f,
			88.7165f,
			89.4124f,
			90.1097f,
			90.8083f,
			91.5082f,
			92.2095f,
			92.912f,
			93.6157f,
			94.3206f,
			95.0267f,
			95.7339f,
			96.4423f,
			97.1518f,
			97.8623f,
			98.5739f,
			99.2864f,
			100,
			100.715f,
			101.43f,
			102.146f,
			102.864f,
			103.582f,
			104.301f,
			105.02f,
			105.741f,
			106.462f,
			107.184f,
			107.906f,
			108.63f,
			109.354f,
			110.078f,
			110.803f,
			111.529f,
			112.255f,
			112.982f,
			113.709f,
			114.436f,
			115.164f,
			115.893f,
			116.622f,
			117.351f,
			118.08f,
			118.81f,
			119.54f,
			120.27f,
			121.001f,
			121.731f,
			122.462f,
			123.193f,
			123.924f,
			124.655f,
			125.386f,
			126.118f,
			126.849f,
			127.58f,
			128.312f,
			129.043f,
			129.774f,
			130.505f,
			131.236f,
			131.966f,
			132.697f,
			133.427f,
			134.157f,
			134.887f,
			135.617f,
			136.346f,
			137.075f,
			137.804f,
			138.532f,
			139.26f,
			139.988f,
			140.715f,
			141.441f,
			142.167f,
			142.893f,
			143.618f,
			144.343f,
			145.067f,
			145.79f,
			146.513f,
			147.235f,
			147.957f,
			148.678f,
			149.398f,
			150.117f,
			150.836f,
			151.554f,
			152.271f,
			152.988f,
			153.704f,
			154.418f,
			155.132f,
			155.845f,
			156.558f,
			157.269f,
			157.979f,
			158.689f,
			159.397f,
			160.104f,
			160.811f,
			161.516f,
			162.221f,
			162.924f,
			163.626f,
			164.327f,
			165.028f,
			165.726f,
			166.424f,
			167.121f,
			167.816f,
			168.51f,
			169.203f,
			169.895f,
			170.586f,
			171.275f,
			171.963f,
			172.65f,
			173.335f,
			174.019f,
			174.702f,
			175.383f,
			176.063f,
			176.741f,
			177.419f,
			178.094f,
			178.769f,
			179.441f,
			180.113f,
			180.783f,
			181.451f,
			182.118f,
			182.783f,
			183.447f,
			184.109f,
			184.77f,
			185.429f,
			186.087f,
			186.743f,
			187.397f,
			188.05f,
			188.701f,
			189.35f,
			189.998f,
			190.644f,
			191.288f,
			191.931f,
			192.572f,
			193.211f,
			193.849f,
			194.484f,
			195.118f,
			195.75f,
			196.381f,
			197.009f,
			197.636f,
			198.261f,
			198.884f,
			199.506f,
			200.125f,
			200.743f,
			201.359f,
			201.972f,
			202.584f,
			203.195f,
			203.803f,
			204.409f,
			205.013f,
			205.616f,
			206.216f,
			206.815f,
			207.411f,
			208.006f,
			208.599f,
			209.189f,
			209.778f,
			210.365f,
			210.949f,
			211.532f,
			212.112f,
			212.691f,
			213.268f,
			213.842f,
			214.415f,
			214.985f,
			215.553f,
			216.12f,
			216.684f,
			217.246f,
			217.806f,
			218.364f,
			218.92f,
			219.473f,
			220.025f,
			220.574f,
			221.122f,
			221.667f,
			222.21f,
			222.751f,
			223.29f,
			223.826f,
			224.361f,
			224.893f,
			225.423f,
			225.951f,
			226.477f,
			227,
			227.522f,
			228.041f,
			228.558f,
			229.073f,
			229.585f,
			230.096f,
			230.604f,
			231.11f,
			231.614f,
			232.115f,
			232.615f,
			233.112f,
			233.606f,
			234.099f,
			234.589f,
			235.078f,
			235.564f,
			236.047f,
			236.529f,
			237.008f,
			237.485f,
			237.959f,
			238.432f,
			238.902f,
			239.37f,
			239.836f,
			240.299f,
			240.76f,
			241.219f,
			241.675f,
			242.13f,
			242.582f,
			243.031f,
			243.479f,
			243.924f,
			244.367f,
			244.808f,
			245.246f,
			245.682f,
			246.116f,
			246.548f,
			246.977f,
			247.404f,
			247.829f,
			248.251f,
			248.671f,
			249.089f,
			249.505f,
			249.918f,
			250.329f,
			250.738f,
			251.144f,
			251.548f,
			251.95f,
			252.35f,
			252.747f,
			253.142f,
			253.535f,
			253.925f,
			254.314f,
			254.7f,
			255.083f,
			255.465f,
			255.844f,
			256.221f,
			256.595f,
			256.968f,
			257.338f,
			257.706f,
			258.071f,
			258.434f,
			258.795f,
			259.154f,
			259.511f,
			259.865f,
			260.217f,
			260.567f,
			260.914f,
			261.259f,
			261.602f,
	};
}

std::vector<float> get_illum_d65()
{
	return std::vector<float>{
		0.0341f,
			0.36014f,
			0.68618f,
			1.01222f,
			1.33826f,
			1.6643f,
			1.99034f,
			2.31638f,
			2.64242f,
			2.96846f,
			3.2945f,
			4.98865f,
			6.6828f,
			8.37695f,
			10.0711f,
			11.7652f,
			13.4594f,
			15.1535f,
			16.8477f,
			18.5418f,
			20.236f,
			21.9177f,
			23.5995f,
			25.2812f,
			26.963f,
			28.6447f,
			30.3265f,
			32.0082f,
			33.69f,
			35.3717f,
			37.0535f,
			37.343f,
			37.6326f,
			37.9221f,
			38.2116f,
			38.5011f,
			38.7907f,
			39.0802f,
			39.3697f,
			39.6593f,
			39.9488f,
			40.4451f,
			40.9414f,
			41.4377f,
			41.934f,
			42.4302f,
			42.9265f,
			43.4228f,
			43.9191f,
			44.4154f,
			44.9117f,
			45.0844f,
			45.257f,
			45.4297f,
			45.6023f,
			45.775f,
			45.9477f,
			46.1203f,
			46.293f,
			46.4656f,
			46.6383f,
			47.1834f,
			47.7285f,
			48.2735f,
			48.8186f,
			49.3637f,
			49.9088f,
			50.4539f,
			50.9989f,
			51.544f,
			52.0891f,
			51.8777f,
			51.6664f,
			51.455f,
			51.2437f,
			51.0323f,
			50.8209f,
			50.6096f,
			50.3982f,
			50.1869f,
			49.9755f,
			50.4428f,
			50.91f,
			51.3773f,
			51.8446f,
			52.3118f,
			52.7791f,
			53.2464f,
			53.7137f,
			54.1809f,
			54.6482f,
			57.4589f,
			60.2695f,
			63.0802f,
			65.8909f,
			68.7015f,
			71.5122f,
			74.3229f,
			77.1336f,
			79.9442f,
			82.7549f,
			83.628f,
			84.5011f,
			85.3742f,
			86.2473f,
			87.1204f,
			87.9936f,
			88.8667f,
			89.7398f,
			90.6129f,
			91.486f,
			91.6806f,
			91.8752f,
			92.0697f,
			92.2643f,
			92.4589f,
			92.6535f,
			92.8481f,
			93.0426f,
			93.2372f,
			93.4318f,
			92.7568f,
			92.0819f,
			91.4069f,
			90.732f,
			90.057f,
			89.3821f,
			88.7071f,
			88.0322f,
			87.3572f,
			86.6823f,
			88.5006f,
			90.3188f,
			92.1371f,
			93.9554f,
			95.7736f,
			97.5919f,
			99.4102f,
			101.228f,
			103.047f,
			104.865f,
			106.079f,
			107.294f,
			108.508f,
			109.722f,
			110.936f,
			112.151f,
			113.365f,
			114.579f,
			115.794f,
			117.008f,
			117.088f,
			117.169f,
			117.249f,
			117.33f,
			117.41f,
			117.49f,
			117.571f,
			117.651f,
			117.732f,
			117.812f,
			117.517f,
			117.222f,
			116.927f,
			116.632f,
			116.336f,
			116.041f,
			115.746f,
			115.451f,
			115.156f,
			114.861f,
			114.967f,
			115.073f,
			115.18f,
			115.286f,
			115.392f,
			115.498f,
			115.604f,
			115.711f,
			115.817f,
			115.923f,
			115.212f,
			114.501f,
			113.789f,
			113.078f,
			112.367f,
			111.656f,
			110.945f,
			110.233f,
			109.522f,
			108.811f,
			108.865f,
			108.92f,
			108.974f,
			109.028f,
			109.082f,
			109.137f,
			109.191f,
			109.245f,
			109.3f,
			109.354f,
			109.199f,
			109.044f,
			108.888f,
			108.733f,
			108.578f,
			108.423f,
			108.268f,
			108.112f,
			107.957f,
			107.802f,
			107.501f,
			107.2f,
			106.898f,
			106.597f,
			106.296f,
			105.995f,
			105.694f,
			105.392f,
			105.091f,
			104.79f,
			105.08f,
			105.37f,
			105.66f,
			105.95f,
			106.239f,
			106.529f,
			106.819f,
			107.109f,
			107.399f,
			107.689f,
			107.361f,
			107.032f,
			106.704f,
			106.375f,
			106.047f,
			105.719f,
			105.39f,
			105.062f,
			104.733f,
			104.405f,
			104.369f,
			104.333f,
			104.297f,
			104.261f,
			104.225f,
			104.19f,
			104.154f,
			104.118f,
			104.082f,
			104.046f,
			103.641f,
			103.237f,
			102.832f,
			102.428f,
			102.023f,
			101.618f,
			101.214f,
			100.809f,
			100.405f,
			100,
			99.6334f,
			99.2668f,
			98.9003f,
			98.5337f,
			98.1671f,
			97.8005f,
			97.4339f,
			97.0674f,
			96.7008f,
			96.3342f,
			96.2796f,
			96.225f,
			96.1703f,
			96.1157f,
			96.0611f,
			96.0065f,
			95.9519f,
			95.8972f,
			95.8426f,
			95.788f,
			95.0778f,
			94.3675f,
			93.6573f,
			92.947f,
			92.2368f,
			91.5266f,
			90.8163f,
			90.1061f,
			89.3958f,
			88.6856f,
			88.8177f,
			88.9497f,
			89.0818f,
			89.2138f,
			89.3459f,
			89.478f,
			89.61f,
			89.7421f,
			89.8741f,
			90.0062f,
			89.9655f,
			89.9248f,
			89.8841f,
			89.8434f,
			89.8026f,
			89.7619f,
			89.7212f,
			89.6805f,
			89.6398f,
			89.5991f,
			89.4091f,
			89.219f,
			89.029f,
			88.8389f,
			88.6489f,
			88.4589f,
			88.2688f,
			88.0788f,
			87.8887f,
			87.6987f,
			87.2577f,
			86.8167f,
			86.3757f,
			85.9347f,
			85.4936f,
			85.0526f,
			84.6116f,
			84.1706f,
			83.7296f,
			83.2886f,
			83.3297f,
			83.3707f,
			83.4118f,
			83.4528f,
			83.4939f,
			83.535f,
			83.576f,
			83.6171f,
			83.6581f,
			83.6992f,
			83.332f,
			82.9647f,
			82.5975f,
			82.2302f,
			81.863f,
			81.4958f,
			81.1285f,
			80.7613f,
			80.394f,
			80.0268f,
			80.0456f,
			80.0644f,
			80.0831f,
			80.1019f,
			80.1207f,
			80.1395f,
			80.1583f,
			80.177f,
			80.1958f,
			80.2146f,
			80.4209f,
			80.6272f,
			80.8336f,
			81.0399f,
			81.2462f,
			81.4525f,
			81.6588f,
			81.8652f,
			82.0715f,
			82.2778f,
			81.8784f,
			81.4791f,
			81.0797f,
			80.6804f,
			80.281f,
			79.8816f,
			79.4823f,
			79.0829f,
			78.6836f,
			78.2842f,
			77.4279f,
			76.5716f,
			75.7153f,
			74.859f,
			74.0027f,
			73.1465f,
			72.2902f,
			71.4339f,
			70.5776f,
			69.7213f,
			69.9101f,
			70.0989f,
			70.2876f,
			70.4764f,
			70.6652f,
			70.854f,
			71.0428f,
			71.2315f,
			71.4203f,
			71.6091f,
			71.8831f,
			72.1571f,
			72.4311f,
			72.7051f,
			72.979f,
			73.253f,
			73.527f,
			73.801f,
			74.075f,
			74.349f,
			73.0745f,
			71.8f,
			70.5255f,
			69.251f,
			67.9765f,
			66.702f,
			65.4275f,
			64.153f,
			62.8785f,
			61.604f,
			62.4322f,
			63.2603f,
			64.0885f,
			64.9166f,
			65.7448f,
			66.573f,
			67.4011f,
			68.2293f,
			69.0574f,
			69.8856f,
			70.4057f,
			70.9259f,
			71.446f,
			71.9662f,
			72.4863f,
			73.0064f,
			73.5266f,
			74.0467f,
			74.5669f,
			75.087f,
			73.9376f,
			72.7881f,
			71.6387f,
			70.4893f,
			69.3398f,
			68.1904f,
			67.041f,
			65.8916f,
			64.7421f,
			63.5927f,
			61.8752f,
			60.1578f,
			58.4403f,
			56.7229f,
			55.0054f,
			53.288f,
			51.5705f,
			49.8531f,
			48.1356f,
			46.4182f,
			48.4569f,
			50.4956f,
			52.5344f,
			54.5731f,
			56.6118f,
			58.6505f,
			60.6892f,
			62.728f,
			64.7667f,
			66.8054f,
			66.4631f,
			66.1209f,
			65.7786f,
			65.4364f,
			65.0941f,
			64.7518f,
			64.4096f,
			64.0673f,
			63.7251f,
			63.3828f,
			63.4749f,
			63.567f,
			63.6592f,
			63.7513f,
			63.8434f,
			63.9355f,
			64.0276f,
			64.1198f,
			64.2119f,
			64.304f,
			63.8188f,
			63.3336f,
			62.8484f,
			62.3632f,
			61.8779f,
			61.3927f,
			60.9075f,
			60.4223f,
			59.9371f,
			59.4519f,
			58.7026f,
			57.9533f,
			57.204f,
			56.4547f,
			55.7054f,
			54.9562f,
			54.2069f,
			53.4576f,
			52.7083f,
			51.959f,
			52.5072f,
			53.0553f,
			53.6035f,
			54.1516f,
			54.6998f,
			55.248f,
			55.7961f,
			56.3443f,
			56.8924f,
			57.4406f,
			57.7278f,
			58.015f,
			58.3022f,
			58.5894f,
			58.8765f,
			59.1637f,
			59.4509f,
			59.7381f,
			60.0253f,
			60.3125f,
	};
}

void optix_raytrace_spectral(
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
	const char* module_data = reinterpret_cast<const char*>(SDL_LoadFile(std::string(SDL_GetBasePath()).append("render_spectral.cu.optixir").c_str(), &module_data_size));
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
		.numPayloadValues = 0,
		.numAttributeValues = 0,
		.pipelineLaunchParamsVariableName = "params",
		.pipelineLaunchParamsSizeInBytes = sizeof(SpectralParams),
		.usesPrimitiveTypeFlags = static_cast<unsigned int>(OptixPrimitiveTypeFlags::OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE),
	};

	OptixModule render_module = 0;
	OPTIX_CHECK(optixModuleCreate(optix_device_context, &module_compile_options, &pipeline_compile_options, module_data, module_data_size, nullptr, nullptr, &render_module));

	SDL_free((void*)(module_data));

	// optix program groups for raygen, miss and hit group programs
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
		},
	};

	OptixProgramGroup hg_pg;
	OPTIX_CHECK(optixProgramGroupCreate(optix_device_context, &hg_pg_desc, 1, &pg_options, nullptr, nullptr, &hg_pg));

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

	const OptixShaderBindingTable sbt = {
		.raygenRecord = d_rg_record,
		.missRecordBase = d_ms_record,
		.missRecordStrideInBytes = static_cast<unsigned int>(ms_record_size),
		.missRecordCount = 1,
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

	// xyz color functions
	auto xyz_color_functions = get_xyz_color_functions();

	CUdeviceptr d_xyz_color_functions = 0;
	size_t color_functions_size = sizeof(glm::vec3) * xyz_color_functions.size();
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_xyz_color_functions), color_functions_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_xyz_color_functions), reinterpret_cast<void*>(xyz_color_functions.data()), color_functions_size, cudaMemcpyHostToDevice));

	// illum A
	auto illum_a = get_illum_a();

	CUdeviceptr d_illum_a = 0;
	size_t illum_a_size = sizeof(float) * illum_a.size();
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_illum_a), illum_a_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_illum_a), reinterpret_cast<float*>(illum_a.data()), illum_a_size, cudaMemcpyHostToDevice));

	// illum d65
	auto illum_d65 = get_illum_d65();

	CUdeviceptr d_illum_d65 = 0;
	size_t illum_d65_size = sizeof(float) * illum_d65.size();
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_illum_d65), illum_d65_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_illum_d65), reinterpret_cast<float*>(illum_d65.data()), illum_d65_size, cudaMemcpyHostToDevice));

	SpectralParams params = {
		.mDAccumPixels = reinterpret_cast<float4*>(d_accum_pixels),
		.mDFinalPixels = reinterpret_cast<float4*>(d_final_pixels),
		.mDRandomStates = reinterpret_cast<uint4*>(d_random_states),
		.mXYZColorFunctions = reinterpret_cast<float3*>(d_xyz_color_functions),
		.mIllumA = reinterpret_cast<float*>(d_illum_a),
		.mIllumD65 = reinterpret_cast<float*>(d_illum_d65),
		.mCurrentSampleCameraIndexMaxBounces = float4(1, static_cast<float>(camera_index), static_cast<float>(max_bounces, 0)),
		.mBackgroundColor = float4(background_color.r, background_color.g, background_color.b, background_color.a),
		.mNumXYZColorFunctionsNumIllumANumIllumD65 = uint4(static_cast<uint32_t>(xyz_color_functions.size()), static_cast<uint32_t>(illum_a.size()), static_cast<uint32_t>(illum_d65.size()), 0),
	};

	CUdeviceptr d_params = 0;
	size_t params_size = sizeof(SpectralParams);
	CU_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_params), params_size));
	CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_params), &params, params_size, cudaMemcpyHostToDevice));

	for (size_t s = 1; s <= max_samples; ++s)
	{
		if (stop_rendering.load())
		{
			break;
		}

		float4 params_member = params.mCurrentSampleCameraIndexMaxBounces;
		params_member.x = static_cast<float>(s);
		params.mCurrentSampleCameraIndexMaxBounces = params_member;
		CU_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_params), &params, params_size, cudaMemcpyHostToDevice));

		OPTIX_CHECK(optixLaunch(pipeline, 0, d_params, params_size, &sbt, static_cast<unsigned int>(mWidth), static_cast<unsigned int>(mHeight), 1));

		CU_CHECK(cudaStreamSynchronize(0));
		CU_CHECK(cudaMemcpy(mPixels, reinterpret_cast<void*>(d_final_pixels), pixels_size, cudaMemcpyDeviceToHost));
	}

	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_xyz_color_functions)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_illum_a)));
	CU_CHECK(cudaFree(reinterpret_cast<void*>(d_illum_d65)));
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