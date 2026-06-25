#include <sutil/vec_math.h>
#include "render.h"

extern "C"
{
	__constant__ RGBParams params;
}

__device__ uint32_t taus_step(uint32_t &z, int S1, int S2, int S3, uint32_t M)
{
	uint32_t b = (((z << S1) ^ z) >> S2);
	z = (((z & M) << S3) ^ b);
	return z;
}

__device__ uint32_t lcg_step(uint32_t &z, uint32_t A, uint32_t C)
{
	z = (A * z + C);
	return z;
}

__device__ float HybridTaus(uint32_t rand_index, uint4 *random_states)
{
	uint4 z = random_states[rand_index];
	float rand = 2.3283064365387e-10f * (taus_step(z.x, 13, 19, 12, 4294967294) ^
										 taus_step(z.y, 2, 25, 4, 4294967288) ^
										 taus_step(z.z, 3, 11, 17, 4294967280) ^
										 lcg_step(z.w, 1664525, 1013904223));

	random_states[rand_index] = z;
	return rand;
}

__device__ uint32_t HybridTausUINT(uint32_t rand_index, uint4 *random_states)
{
	uint4 z = random_states[rand_index];
	uint32_t rand = (taus_step(z.x, 13, 19, 12, 4294967294) ^
					 taus_step(z.y, 2, 25, 4, 4294967288) ^
					 taus_step(z.z, 3, 11, 17, 4294967280) ^
					 lcg_step(z.w, 1664525, 1013904223));

	random_states[rand_index] = z;
	return rand;
}

__device__ float Halton(uint32_t base, uint32_t index)
{
	float result = 0.0;
	float digit_weight = 1.0;

	while (index > 0)
	{
		digit_weight = digit_weight / float(base);
		uint32_t numerator = index % base;
		result += float(numerator) * digit_weight;
		index = index / base;
	}

	return result;
}

__device__ float4 matmul4(float4 matrix[4], float4 v)
{
	return float4(
		dot(matrix[0], v),
		dot(matrix[1], v),
		dot(matrix[2], v),
		dot(matrix[3], v));
}

__device__ float3 matmul3(float3 matrix[3], float3 v)
{
	return float3(
		dot(matrix[0], v),
		dot(matrix[1], v),
		dot(matrix[2], v));
}

__device__ void generate_tbn(float3 n, float3 *out_tbn)
{
	float3 a = abs(n.z) > 0.9f ? float3(0, 1, 0) : float3(0, 0, 1);
	// need to optimize this
	float3 b = normalize(cross(n, a));
	float3 t = normalize(cross(n, b));
	t = normalize(t - dot(t, n) * n);
	b = normalize(cross(n, a));

	out_tbn[0] = float3(t.x, b.x, n.x);
	out_tbn[1] = float3(t.y, b.y, n.y);
	out_tbn[2] = float3(t.z, b.z, n.z);
}

__device__ float3 point_in_sphere(float3 center, float radius, uint32_t rand_index)
{
	uint32_t index_0 = HybridTausUINT(rand_index, params.mDRandomStates);
	uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);
	uint32_t index_2 = HybridTausUINT(rand_index, params.mDRandomStates);

	float3 point = float3(
		Halton(2, index_0),
		Halton(3, index_1),
		Halton(5, index_2));

	point = point * 2 - 1;
	point *= radius;

	return point + center;
}

__device__ Ray generate_ray(unsigned int width, unsigned int height, unsigned int x, unsigned int y, unsigned int rand_index)
{
	float2 pixel_center = float2(x, y) + float2(0.5, 0.5);
	float2 in_uv = pixel_center / float2(width, height);

	uint32_t index_0 = HybridTausUINT(rand_index, params.mDRandomStates);
	uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);

	float2 d_offset = (float2(Halton(2, index_0), Halton(3, index_1)) * 2.f - 1.f) / float2(width, height);
	float2 d2 = in_uv * 2.f - 1.f; // + d_offset;
	float4 d = float4(d2.x, d2.y, 1, 1);

	unsigned int camera_index = params.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount.y;
	OptixCamera camera = *(params.mDCameras + camera_index);
	float4 target = matmul4(camera.mProjInverse, d);
	float4 origin = matmul4(camera.mViewInverse, float4(0, 0, 0, 1));
	float4 direction = matmul4(camera.mViewInverse, normalize(float4(target.x, target.y, target.z, 0)));

	return Ray{
		.mOrigin = float3(origin.x, origin.y, origin.z),
		.mTMin = 0.0001,
		.mDirection = float3(direction.x, direction.y, direction.z),
		.mTMax = 100000,
	};
}

struct Payload
{
	float4 base_color = float4(0, 0, 0, 1);
	float4 emission = float4(0, 0, 0, 1);
	float4 position = float4(0, 0, 0, 1);
	float4 normal = float4(0, 0, 1, 1);
	float3 tbn[3] = {float3(0), float3(0), float3(0)};
	float3 padding[2];
	float4 prev_position = float4(0, 0, 0, 1);
	float4 prev_normal = float4(0, 0, 0, 1);
	float4 uv_metal_rough = float4(0, 0, 1, 1);
	float4 transmission_ior_mesh_emitter_index_primitive_index = float4(0, 1.5, 0, 0);
	uint4 prev_hit_specular_is_hit = uint4(0, 0, 0, 0);
};

struct HitData
{
	float3 tbn[3] = {float3(0), float3(0), float3(0)};
	float4 base_color = float4(0, 0, 0, 1);
	float4 emission = float4(0, 0, 0, 1);
	float3 position = float3(0, 0, 0);
	float3 normal = float3(0, 0, 0);
	float3 prev_position = float3(0, 0, 0);
	float3 prev_normal = float3(0, 0, 0);
	float2 uv = float2(0, 0);
	float metal = 1;
	float rough = 1;
	float transmission = 0;
	float ior = 1.5;
	unsigned int mesh_emitter_index = 0;
	bool is_backface = false;
};

__device__ float get_projected_area(unsigned int primitive_index, float3 direction)
{
	float projected_area = 0;
	OptixPrimitive primitive = params.mDPrimitives[primitive_index];

	for (unsigned int t = 0; t < primitive.mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles.w; ++t)
	{
		OptixTriangle triangle = primitive.mDTriangles[t];

		projected_area += max(dot(triangle.mNormal, direction), 0.f) * triangle.mArea;
	}

	return projected_area;
}

struct Sample
{
	float3 wi;
	float theta;
};

__device__ Sample tr_ggx_sample_hemisphere(float3 *tbn, float3 v, uint32_t rand_index, float roughness)
{
	uint32_t index_0 = HybridTausUINT(rand_index, params.mDRandomStates);
	uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);

	float u_rand = Halton(2, index_0);
	float v_rand = Halton(3, index_1);
	float a = roughness * roughness;
	float theta = atan(a * (sqrt(u_rand / (1 - u_rand))));
	float phi = 2.f * M_PIf * v_rand;

	float3 h = matmul3(tbn, float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)));

	return Sample{
		.wi = reflect(-v, h),
		.theta = theta};
}

__device__ float fresnel_metallic(float3 l, float3 v)
{
	float3 h = normalize(l + v);
	float v_dot_h = dot(v, h);

	if (isnan(v_dot_h))
	{
		return 0;
	}

	float avoid_pow = max(1.f - dot(v, h), 0.1f);

	return avoid_pow * avoid_pow * avoid_pow * avoid_pow * avoid_pow;
}

__device__ float fresnel_dielectric(float3 n, float3 l, float eta)
{
	float3 i = l;

	float cos_theta_i = dot(i, n);
	if (cos_theta_i < 0)
	{
		n = -n;
		cos_theta_i = -cos_theta_i;
		eta = 1 / eta;
	}

	float sin_2_theta_i = 1 - (cos_theta_i * cos_theta_i);
	float sin_2_theta_t = sin_2_theta_i / (eta * eta);
	if (sin_2_theta_t >= 1)
	{
		return 1;
	}
	float cos_theta_t = clamp(sqrt(1 - sin_2_theta_t), -1.f, 1.f);

	float r_parl = ((eta * cos_theta_i) - cos_theta_t) / ((eta * cos_theta_i) + cos_theta_t);
	float r_perp = (cos_theta_i - (eta * cos_theta_t)) / (cos_theta_i + (eta * cos_theta_t));

	return 0.5f * ((r_parl * r_parl) + (r_perp * r_perp));
}

__device__ float3 tr_ggx_sample_transmission(float3 n, float3 v, float eta, uint32_t rand_index, float roughness, bool is_backface)
{
	float3 i = v;

	float cos_theta_i = dot(i, n);
	if (is_backface)
	{
		eta = 1 / eta;
	}

	float sin_2_theta_i = max(1 - (cos_theta_i * cos_theta_i), 0.f);
	float sin_2_theta_t = sin_2_theta_i / (eta * eta);

	float3 wi;

	if (sin_2_theta_t >= 1)
	{
		wi = reflect(-i, n);
	}
	else
	{
		float cos_theta_t = clamp(sqrt(1 - sin_2_theta_t), -1.f, 1.f);

		float3 r = (-i / eta) + (cos_theta_i / eta - cos_theta_t) * n;

		wi = r;
	}

	n = wi;

	float3 t_ref = abs(n.z) > 0.9999f ? float3(0, 1, 0) : float3(0, 0, 1);

	float3 b = normalize(cross(n, t_ref));
	float3 t = cross(n, b);

	float3 tbn[3] = {
		float3(t.x, b.x, n.x),
		float3(t.y, b.y, n.y),
		float3(t.z, b.z, n.z)};

	uint32_t index_0 = HybridTausUINT(rand_index, params.mDRandomStates);
	uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);

	float u_rand = Halton(2, index_0);
	float v_rand = Halton(3, index_1);

	float a = roughness * roughness;
	float theta = atan(a * (sqrt(u_rand / (1 - u_rand))));
	float phi = 2 * M_PIf * v_rand;

	float3 h = matmul3(tbn, float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)));

	return h;
}

__device__ float3 cosine_sample_hemisphere(float3 *tbn, uint32_t rand_index)
{
	uint32_t index_0 = HybridTausUINT(rand_index, params.mDRandomStates);
	uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);

	float theta = asin(sqrt(Halton(2, index_0)));
	float phi = 2 * M_PIf * Halton(3, index_1);

	float3 h = matmul3(tbn, float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)));

	return h;
}

__device__ float4 srgb_to_linear(float4 srgb)
{
	return float4(
		srgb.x <= 0.04045f ? srgb.x / 12.92f : pow(((srgb.x + 0.055f) / 1.055f), 2.4f),
		srgb.y <= 0.04045f ? srgb.y / 12.92f : pow(((srgb.y + 0.055f) / 1.055f), 2.4f),
		srgb.z <= 0.04045f ? srgb.z / 12.92f : pow(((srgb.z + 0.055f) / 1.055f), 2.4f),
		srgb.w);
}

__device__ HitData get_hit_data(unsigned int object_index, unsigned int object_primitive_index, float2 tmp_bary_coords, float t_max, float3 ray_org, float3 ray_dir)
{
	OptixPrimitive primitive = params.mDPrimitives[object_index];
	uint3 index_triplet = primitive.mDIndices[object_primitive_index];

	float3 bary_coords = float3(tmp_bary_coords.x, tmp_bary_coords.y, 1 - tmp_bary_coords.x - tmp_bary_coords.y);

	float4 uv_0 = (primitive.mDVertices[index_triplet.x].mUV * bary_coords.z +
				   primitive.mDVertices[index_triplet.y].mUV * bary_coords.x +
				   primitive.mDVertices[index_triplet.z].mUV * bary_coords.y);

	float2 uv = float2(uv_0.x, uv_0.y);

	float4 normal = (primitive.mDVertices[index_triplet.x].mNormal * bary_coords.z +
					 primitive.mDVertices[index_triplet.y].mNormal * bary_coords.x +
					 primitive.mDVertices[index_triplet.z].mNormal * bary_coords.y);
	float4 tangent = (primitive.mDVertices[index_triplet.x].mTangent * bary_coords.z +
					  primitive.mDVertices[index_triplet.y].mTangent * bary_coords.x +
					  primitive.mDVertices[index_triplet.z].mTangent * bary_coords.y);

	tangent *= tangent.w;
	float3 n = float3(normal.x, normal.y, normal.z);
	float3 t = float3(tangent.x, tangent.y, tangent.z);
	t = normalize(t - dot(n, t) * n);

	OptixMaterial material = params.mDMaterials[primitive.mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles.x];

	bool is_backface = false;
	float ior = material.mTransmissionMetalRoughFactorIOR.w;

	if (dot(ray_dir, n) > 0)
	{
		n = -n;
		t = -t;
		is_backface = true;
	}

	float3 b = (cross(n, t));
	float3 tbn[3] = {
		float3(t.x, b.x, n.x),
		float3(t.y, b.y, n.y),
		float3(t.z, b.z, n.z)};

	float4 base_color = material.mBaseColorFactor * srgb_to_linear(tex2D<float4>(params.mDTextureObjects[material.mBaseColorNormalMetalRoughEmissiveTextureIndex.x], uv.x, uv.y));
	float4 emission = material.mEmissionFactor * srgb_to_linear(tex2D<float4>(params.mDTextureObjects[material.mBaseColorNormalMetalRoughEmissiveTextureIndex.w], uv.x, uv.y));
	float transmission = material.mTransmissionMetalRoughFactorIOR.x * tex2D<float4>(params.mDTextureObjects[material.mTransmissionTextureIndex.x], uv.x, uv.y).x;
	float4 metalrough_color = tex2D<float4>(params.mDTextureObjects[material.mBaseColorNormalMetalRoughEmissiveTextureIndex.z], uv.x, uv.y);
	float2 metalrough = float2(material.mTransmissionMetalRoughFactorIOR.y, material.mTransmissionMetalRoughFactorIOR.z) * float2(metalrough_color.z, metalrough_color.y);

	// index 0 is default texture of 1 1 1 1, default normal value is 0 0 1.
	// Check is required, to prevent getting the wrong normal value.
	// we can have a default normal texture.. hmmmm !?!?!?
	if (material.mBaseColorNormalMetalRoughEmissiveTextureIndex.y > 0)
	{
		float4 normal_color_4 = tex2D<float4>(params.mDTextureObjects[material.mBaseColorNormalMetalRoughEmissiveTextureIndex.y], uv.x, uv.y);
		float3 normal_color = float3(normal_color_4.x, normal_color_4.y, normal_color_4.z) * 2 - 1;

		n = matmul3(tbn, normal_color);
		generate_tbn(n, tbn); // re align tbn with the new normal
	}

	float3 position = ray_org + t_max * ray_dir;

	HitData hd = {
		.base_color = base_color,
		.emission = emission,
		.position = position,
		.normal = n,
		.uv = uv,
		.metal = metalrough.x,
		.rough = metalrough.y,
		.transmission = transmission,
		.ior = ior,
		.mesh_emitter_index = primitive.mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles.y,
		.is_backface = is_backface,
	};

	hd.tbn[0] = tbn[0];
	hd.tbn[1] = tbn[1];
	hd.tbn[2] = tbn[2];

	return hd;
}

__device__ float4 get_diffuse_from_mesh_emitter(float3 n, float3 l, float3 hit_position, float4 base_color, float distance, unsigned int m, float4 throughput)
{
	float4 final_color = float4(0);
	float NdotL = dot(n, l);

	if (NdotL > 0)
	{
		const Ray diffuse_ray = {
			.mOrigin = hit_position + 0.0001f * n,
			.mTMin = 0.0001,
			.mDirection = l,
			.mTMax = distance + 0.01f,
		};

		unsigned int is_hit = 0;
		unsigned int object_index = 0;
		unsigned int objec_primitive_index = 0;
		unsigned int bary_coords_x = 0;
		unsigned int bary_coords_y = 0;
		unsigned int t_max = 0;

		optixTrace(params.mIAS, diffuse_ray.mOrigin, diffuse_ray.mDirection, diffuse_ray.mTMin, diffuse_ray.mTMax, 0, MESH_MASK, 0, 0, 1, 0, is_hit, object_index, objec_primitive_index, bary_coords_x, bary_coords_y, t_max);

		if (is_hit == 1)
		{
			HitData hd = get_hit_data(object_index, objec_primitive_index, float2(__uint_as_float(bary_coords_x), __uint_as_float(bary_coords_y)), __uint_as_float(t_max), diffuse_ray.mOrigin, diffuse_ray.mDirection);
			if (hd.mesh_emitter_index == m)
			{
				final_color += (throughput * base_color * NdotL * hd.emission * get_projected_area(params.mDMeshEmitterIndices[m], -l)) / (1 + (distance * distance));
			}
		}
	}

	return final_color;
}

__device__ float4 get_diffuse_from_light(OptixLight light, float3 n, float3 hit_position, float4 base_color, uint32_t rand_index, unsigned int li, float4 throughput)
{
	float4 final_color = float4(0);

	if (light.mRadiusInnerOuterAngleType.w == 0)
	{
		float3 center = hit_position - float3(light.mDirection.x, light.mDirection.y, light.mDirection.z) * 10000.f;
		float3 point_in_light = point_in_sphere(center, light.mRadiusInnerOuterAngleType.x, rand_index);
		float3 l = normalize(point_in_light - hit_position);
		float distance = length(point_in_light - hit_position);

		float NdotL = dot(n, l);

		if (NdotL > 0)
		{
			const Ray diffuse_ray = {
				.mOrigin = hit_position + 0.0001f * n,
				.mTMin = 0.0001,
				.mDirection = l,
				.mTMax = distance,
			};

			unsigned int is_hit = 0;
			unsigned int object_index = 0;
			unsigned int object_primitive_index = 0;
			unsigned int bary_coords_x = 0;
			unsigned int bary_coords_y = 0;
			unsigned int t_max = 0;

			optixTrace(params.mIAS, diffuse_ray.mOrigin, diffuse_ray.mDirection, diffuse_ray.mTMin, diffuse_ray.mTMax, 0, MESH_MASK, 0, 0, 1, 0, is_hit, object_index, object_primitive_index, bary_coords_x, bary_coords_y, t_max);

			if (is_hit == 0)
			{
				final_color += (throughput * base_color * NdotL * light.mIntensity);
			}
		}
	}
	else if (light.mRadiusInnerOuterAngleType.w == 1)
	{
		float3 point_in_light = point_in_sphere(float3(light.mPosition.x, light.mPosition.y, light.mPosition.z), light.mRadiusInnerOuterAngleType.x, rand_index);
		float3 l = normalize(point_in_light - hit_position);
		float distance = length(point_in_light - hit_position);

		float NdotL = dot(n, l);

		if (NdotL > 0)
		{
			const Ray diffuse_ray = {
				.mOrigin = hit_position + 0.0001f * n,
				.mTMin = 0.0001,
				.mDirection = l,
				.mTMax = distance,
			};

			unsigned int is_hit = 0;
			unsigned int object_index = 0;
			unsigned int object_primitive_index = 0;
			unsigned int bary_coords_x = 0;
			unsigned int bary_coords_y = 0;
			unsigned int t_max = 0;

			optixTrace(params.mIAS, diffuse_ray.mOrigin, diffuse_ray.mDirection, diffuse_ray.mTMin, diffuse_ray.mTMax, 0, MESH_MASK, 0, 0, 1, 0, is_hit, object_index, object_primitive_index, bary_coords_x, bary_coords_y, t_max);

			if (is_hit == 0)
			{
				final_color += (throughput * base_color * NdotL * light.mIntensity) / (1 + (distance * distance));
			}
		}
	}
	else if (light.mRadiusInnerOuterAngleType.w == 2)
	{
		float3 point_in_light = point_in_sphere(float3(light.mPosition.x, light.mPosition.y, light.mPosition.z), light.mRadiusInnerOuterAngleType.x, rand_index);
		float3 l = normalize(point_in_light - hit_position);
		float distance = length(point_in_light - hit_position);

		float NdotL = dot(n, l);

		if (NdotL > 0)
		{
			const Ray diffuse_ray = {
				.mOrigin = hit_position + 0.0001f * n,
				.mTMin = 0.0001,
				.mDirection = l,
				.mTMax = distance,
			};

			unsigned int is_hit = 0;
			unsigned int object_index = 0;
			unsigned int object_primitive_index = 0;
			unsigned int bary_coords_x = 0;
			unsigned int bary_coords_y = 0;
			unsigned int t_max = 0;

			optixTrace(params.mIAS, diffuse_ray.mOrigin, diffuse_ray.mDirection, diffuse_ray.mTMin, diffuse_ray.mTMax, 0, MESH_MASK, 0, 0, 1, 0, is_hit, object_index, object_primitive_index, bary_coords_x, bary_coords_y, t_max);

			if (is_hit == 0)
			{
				float cos_x = dot(normalize(hit_position - point_in_light), float3(light.mDirection.x, light.mDirection.y, light.mDirection.z));

				float cos_inner_cone = light.mRadiusInnerOuterAngleType.y;
				float cos_outer_cone = light.mRadiusInnerOuterAngleType.z;

				float ratio = clamp((cos_x - cos_outer_cone) / (cos_inner_cone - cos_outer_cone), 0.f, 1.f);

				final_color += (throughput * base_color * NdotL * light.mIntensity * ratio) / (1 + (distance * distance));
			}
		}
	}

	return final_color;
}

__device__ float4 get_diffuse_for_all(float4 base_color, float3 position, float3 normal, float4 throughput, unsigned int mesh_emitter_index, uint32_t rand_index)
{
	float4 final_color = float4(0);

	unsigned int mesh_emitter_count = params.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount.w;
	for (unsigned int m = 0; m < mesh_emitter_count; ++m)
	{
		if (mesh_emitter_index == m)
		{
			continue;
		}

		OptixPrimitive mesh_emitter = params.mDPrimitives[params.mDMeshEmitterIndices[m]];
		uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);
		uint32_t point_index = (unsigned int)((Halton(2, index_1) * mesh_emitter.mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles.z) - 1);
		float3 point_in_light = mesh_emitter.mDRandomPoints[point_index];

		float3 l = normalize(point_in_light - position);

		final_color += get_diffuse_from_mesh_emitter(normal, l, position, base_color, length(point_in_light - position), m, throughput);
	}

	for (unsigned int li = 0; li < params.mDLightsCount.x; ++li)
	{
		OptixLight light = params.mDLights[li];
		final_color += get_diffuse_from_light(light, normal, position, base_color, rand_index, li, throughput);
	}

	return final_color;
}

struct ShadingResult
{
	float4 color;
	float3 wi;
};

__device__ ShadingResult get_direct_color(float3 *tbn, float4 base_color, float3 position, float3 normal, float2 uv, float metal, float rough, float transmission, float ior, float3 v, unsigned int mesh_emitter_index, bool is_backface, uint32_t rand_index, float4 &inout_throughput, bool &inout_prev_hit_specular, bool &inout_is_transmitting)
{
	ShadingResult sr = {};

	uint32_t index_0 = HybridTausUINT(rand_index, params.mDRandomStates);
	float is_metal = Halton(2, index_0);

	sr.wi = tr_ggx_sample_hemisphere(tbn, v, rand_index, rough).wi;

	if (metal > is_metal)
	{
		uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);
		float is_fresnel = Halton(3, index_1);
		float fresnel = fresnel_metallic(sr.wi, v);

		if (fresnel < is_fresnel)
		{
			inout_throughput *= base_color;
		}

		inout_is_transmitting = false;
		inout_prev_hit_specular = true;
	}
	else
	{
		uint32_t index_1 = HybridTausUINT(rand_index, params.mDRandomStates);
		float is_fresnel = Halton(3, index_1);
		float fresnel = fresnel_dielectric(normal, sr.wi, ior);

		if (fresnel < is_fresnel)
		{
			uint32_t index_2 = HybridTausUINT(rand_index, params.mDRandomStates);
			float is_transmitting = Halton(5, index_2);
			if (transmission > is_transmitting)
			{
				sr.wi = tr_ggx_sample_transmission(normal, v, ior, rand_index, rough, is_backface);
				inout_throughput *= base_color;
				inout_prev_hit_specular = true;
				inout_is_transmitting = true;
			}
			else
			{
				sr.color += get_diffuse_for_all(base_color, position, normal, inout_throughput, mesh_emitter_index, rand_index);
				sr.wi = cosine_sample_hemisphere(tbn, rand_index);
				inout_throughput *= base_color / M_PIf;
				inout_prev_hit_specular = false;
				inout_is_transmitting = false;
			}
		}
		else
		{
			inout_prev_hit_specular = true;
			inout_is_transmitting = false;
		}
	}

	return sr;
}

extern "C" __global__ void __raygen__rg()
{
	uint3 launch_index = optixGetLaunchIndex();
	uint3 launch_size = optixGetLaunchDimensions();

	unsigned int pixel_index = launch_index.y * launch_size.x + launch_index.x;

	Ray indirect_ray = generate_ray(launch_size.x, launch_size.y, launch_index.x, launch_index.y, pixel_index);

	float4 throughput = float4(1, 1, 1, 1);
	float4 final_color = float4(0, 0, 0, 1);
	unsigned int max_bounces = params.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount.z;

	unsigned int is_hit = 0;
	unsigned int object_index = 0;
	unsigned int object_primitive_index = 0;
	unsigned int bary_coords_x = 0;
	unsigned int bary_coords_y = 0;
	unsigned int t_max = 0;

	bool prev_hit_specular = false;
	bool prev_hit_transmission = false;

	for (unsigned int b = 0; b <= max_bounces; ++b)
	{
		optixTrace(params.mIAS, indirect_ray.mOrigin, indirect_ray.mDirection, indirect_ray.mTMin, indirect_ray.mTMax, 0.f, MESH_MASK, 0, 0, 1, 0, is_hit, object_index, object_primitive_index, bary_coords_x, bary_coords_y, t_max);

		if (is_hit == 1)
		{
			HitData hd = get_hit_data(object_index, object_primitive_index, float2(__uint_as_float(bary_coords_x), __uint_as_float(bary_coords_y)), __uint_as_float(t_max), indirect_ray.mOrigin, indirect_ray.mDirection);

			if (b == 0)
			{
				final_color += hd.emission;
			}

			if (prev_hit_specular && (hd.emission.x > 0 || hd.emission.y > 0 || hd.emission.z > 0))
			{
				final_color += throughput * hd.emission;

				if (!prev_hit_transmission)
					break;
			}

			ShadingResult sr = get_direct_color(hd.tbn, hd.base_color, hd.position, hd.normal, hd.uv, hd.metal, hd.rough, hd.transmission, hd.ior, -indirect_ray.mDirection, hd.mesh_emitter_index, hd.is_backface, pixel_index, throughput, prev_hit_specular, prev_hit_transmission);
			final_color += sr.color;
			indirect_ray.mDirection = sr.wi;

			// offset the origin of the ray ever so slightly to prevent self intersection
			if (prev_hit_transmission)
			{
				indirect_ray.mOrigin = hd.position + 0.0001f * sr.wi;
			}
			else
			{
				indirect_ray.mOrigin = hd.position + 0.0001f * hd.normal;
			}

			// Russian Roulette
			if (b >= 2)
			{
				float t = max(throughput.x, max(throughput.y, throughput.z));
				uint32_t index_0 = HybridTausUINT(pixel_index, params.mDRandomStates);

				if (Halton(2, index_0) > t)
				{
					break;
				}

				throughput *= 1 / t;
			}
		}
		else
		{
			final_color += throughput * params.mBackgroundColor;
			break;
		}
	}

	params.mDAccumPixels[pixel_index] += final_color;
	params.mDFinalPixels[pixel_index] = params.mDAccumPixels[pixel_index] / params.mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount.x;
}

extern "C" __global__ void __miss__ms()
{
	optixSetPayload_0(0);
}

extern "C" __global__ void __anyhit__ah()
{
	HGData *hg_data = (HGData *)optixGetSbtDataPointer();
	OptixPrimitive *primitive = params.mDPrimitives + hg_data->mSceneObjectIndex;
	uint3 index_triplet = *(primitive->mDIndices + optixGetPrimitiveIndex());

	float2 tmp_bary_coords = optixGetTriangleBarycentrics();
	float3 bary_coords = float3(
		tmp_bary_coords.x, tmp_bary_coords.y, 1 - tmp_bary_coords.x - tmp_bary_coords.y);

	float4 uv_0 = primitive->mDVertices[index_triplet.x].mUV * bary_coords.z +
				  primitive->mDVertices[index_triplet.y].mUV * bary_coords.x +
				  primitive->mDVertices[index_triplet.z].mUV * bary_coords.y;
	float2 uv = float2(uv_0.x, uv_0.y);

	OptixMaterial material = *(params.mDMaterials + primitive->mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles.x);
	float4 base_color = material.mBaseColorFactor * srgb_to_linear(tex2D<float4>(params.mDTextureObjects[material.mBaseColorNormalMetalRoughEmissiveTextureIndex.x], uv.x, uv.y));

	if (base_color.w < 0.1f)
	{
		optixIgnoreIntersection();
	}
}

extern "C" __global__ void __closesthit__ch()
{
	// is_hit
	optixSetPayload_0(1);

	HGData *hg_data = (HGData *)optixGetSbtDataPointer();
	// object index
	optixSetPayload_1(hg_data->mSceneObjectIndex);

	// optix primitive index
	optixSetPayload_2(optixGetPrimitiveIndex());

	// bary coords xy
	float2 bary_coords = optixGetTriangleBarycentrics();
	optixSetPayload_3(__float_as_uint(bary_coords.x));
	optixSetPayload_4(__float_as_uint(bary_coords.y));

	// tmax
	optixSetPayload_5(__float_as_uint(optixGetRayTmax()));
}