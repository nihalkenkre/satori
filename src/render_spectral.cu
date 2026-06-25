#include <sutil/vec_math.h>
#include "render.h"

extern "C" {
	__constant__ float CIE_Y_INTEGRAL = 106.856895f;
	__constant__ uint32_t BASE_WAVELENGTH = 360;
	__constant__ SpectralParams params;
}

__device__ uint32_t taus_step(uint32_t& z, int S1, int S2, int S3, uint32_t M)
{
	uint32_t b = (((z << S1) ^ z) >> S2);
	z = (((z & M) << S3) ^ b);
	return z;
}

__device__ uint32_t lcg_step(uint32_t& z, uint32_t A, uint32_t C)
{
	z = (A * z + C);
	return z;
}

__device__ float hybrid_taus(uint32_t rand_index, uint4* random_states)
{
	uint4 z = random_states[rand_index];
	float rand = 2.3283064365387e-10f * (taus_step(z.x, 13, 19, 12, 4294967294) ^
		taus_step(z.y, 2, 25, 4, 4294967288) ^
		taus_step(z.z, 3, 11, 17, 4294967280) ^
		lcg_step(z.w, 1664525, 1013904223));

	random_states[rand_index] = z;
	return rand;
}

__device__ uint32_t hybrid_taus_uint(uint32_t rand_index, uint4* random_states)
{
	uint4 z = random_states[rand_index];
	uint32_t rand = (taus_step(z.x, 13, 19, 12, 4294967294) ^
		taus_step(z.y, 2, 25, 4, 4294967288) ^
		taus_step(z.z, 3, 11, 17, 4294967280) ^
		lcg_step(z.w, 1664525, 1013904223));

	random_states[rand_index] = z;
	return rand;
}

__device__ float halton(uint32_t base, uint32_t index)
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

__device__ float radiance_at_temp_wavelength(float temp, float lambda)
{
	if (temp <= 0)
		return 0;

	const float c = 299792458;
	const float h = 6.62606957e-34f;
	const float kb = 1.3806488e-23f;

	const float l = lambda * 1e-9f;
	return (2 * h * c * c) / (pow(l, 5) * (exp((h * c) / (l * kb * temp)) - 1));
}

__device__ float3 xyz_to_rgb(float3 xyz)
{
	return float3(
		3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
		-0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
		0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z
	);
}

extern "C" __global__ void __raygen__rg()
{
	uint3 launch_index = optixGetLaunchIndex();
	uint3 launch_size = optixGetLaunchDimensions();

	unsigned int pixel_index = launch_index.y * launch_size.x + launch_index.x;

	uint32_t index_0 = hybrid_taus_uint(pixel_index, params.mDRandomStates);
	uint32_t hero_wavelength_index = halton(2, index_0) * float(params.mNumXYZColorFunctionsNumIllumANumIllumD65.x);
	uint32_t lambda = hero_wavelength_index;// + 360;

	float T = 6504;
	uint32_t lambda_max = 160;//2.8977721e-3f / T;
	float normalization_factor = 1 / params.mIllumD65[lambda_max]; //radiance_at_temp_wavelength(T, lambda_max * 1e9f);
	float Le = params.mIllumD65[lambda];// radiance_at_temp_wavelength(T, lambda);

	float3 xyz = Le * normalization_factor * params.mXYZColorFunctions[hero_wavelength_index];
	float3 rgb = xyz_to_rgb(xyz);
	float4 accum_color = float4(rgb.x, rgb.y, rgb.z, 1);

	// printf("xyz: %f %f %f, rgb: %f %f %f\n", xyz.x, xyz.y, xyz.z, rgb.x, rgb.y, rgb.z);
	// printf("%f %f %f\n", xyz.x, xyz.y, xyz.z);

	// if (pixel_index <= params.mNumXYZColorFunctions.x)
	// {
	//     params.mDAccumPixels[pixel_index] += float4(
	//         params.mXYZColorFunctions[pixel_index].x,
	//         params.mXYZColorFunctions[pixel_index].y,
	//         params.mXYZColorFunctions[pixel_index].z,
	//         1
	//      );
	// }
	// else 
	// {
	//     params.mDAccumPixels[pixel_index] += float4(float(launch_index.x) / float(launch_size.x), float(launch_index.y) / float(launch_size.y), 1, 1);
	// }

	params.mDAccumPixels[pixel_index] += accum_color;
	params.mDFinalPixels[pixel_index] = params.mDAccumPixels[pixel_index] / params.mCurrentSampleCameraIndexMaxBounces.x;
}

extern "C" __global__ void __miss__ms()
{
}

extern "C" __global__ void __closesthit__ch()
{
}