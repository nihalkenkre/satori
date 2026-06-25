#include <optix.h>

#define MESH_MASK 1

struct Ray
{
	float3 mOrigin;
	float mTMin;
	float3 mDirection;
	float mTMax;
};

struct SBTRGRecord
{
	__align__(OPTIX_SBT_RECORD_ALIGNMENT)
		char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct SBTMSRecord
{
	__align__(OPTIX_SBT_RECORD_ALIGNMENT)
		char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct HGData
{
	unsigned int mSceneObjectIndex;
};

struct SBTHGRecord
{
	__align__(OPTIX_SBT_RECORD_ALIGNMENT)
		char header[OPTIX_SBT_RECORD_HEADER_SIZE];

	HGData data;
};

struct OptixCamera
{
	float4 mViewProj[4];
	float4 mViewInverse[4];
	float4 mProjInverse[4];
};

struct OptixImage
{
	float4* mDPixels;
	uint4 mWidthHeight;
};

struct OptixTexture
{
	cudaArray_t mDPixelsArray;
	cudaTextureObject_t mDTextureObject;
};

struct OptixMaterial
{
	float4 mBaseColorFactor;
	float4 mEmissionFactor;
	float4 mTransmissionMetalRoughFactorIOR;

	uint4 mBaseColorNormalMetalRoughEmissiveTextureIndex;
	uint4 mTransmissionTextureIndex;
};

struct OptixTriangle
{
	float3 mNormal;
	float mArea;
};

struct OptixVertex
{
	float4 mTangent;
	float4 mNormal;
	float4 mUV;
};

struct OptixLight
{
	float4 mPosition;
	float4 mDirection;
	float4 mIntensity;
	float4 mRadiusInnerOuterAngleType;
};

struct OptixPrimitive
{
	uint3* mDIndices;
	OptixVertex* mDVertices;
	OptixTriangle* mDTriangles;
	float3* mDRandomPoints;

	uint4 mMaterialIndexMeshEmitterIndexNumRandomPointsNumTriangles = uint4(0, UINT32_MAX, 0, 0);
};

struct RGBParams
{
	float4* mDAccumPixels;
	float4* mDFinalPixels;
	uint4* mDRandomStates;
	OptixLight* mDLights;
	OptixCamera* mDCameras;
	cudaTextureObject_t* mDTextureObjects;
	OptixMaterial* mDMaterials;
	OptixPrimitive* mDPrimitives;
	unsigned int* mDMeshEmitterIndices;
	OptixTraversableHandle mIAS;
	float4 mCurrentSampleCameraIndexMaxBouncesMeshEmitterCount;
	uint4 mDLightsCount;
	float4 mBackgroundColor;
};

struct SpectralParams
{
	float4* mDAccumPixels;
	float4* mDFinalPixels;
	uint4* mDRandomStates;
	float3* mXYZColorFunctions;
	float* mIllumA;
	float* mIllumD65;
	float4 mCurrentSampleCameraIndexMaxBounces;
	float4 mBackgroundColor;
	uint4 mNumXYZColorFunctionsNumIllumANumIllumD65;
};