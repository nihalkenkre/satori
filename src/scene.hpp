#pragma once

struct cgltf_data;
struct cgltf_primitive;

typedef enum SceneSamplerWrapMode {
	ClampToEdge,
	MirroredRepeat,
	Repeat,
} SceneSamplerWrapMode;

typedef enum SceneSamplerFilterType {
	Undefined,
	Nearest,
	Linear,
	NearestMipmapNearest,
	LinearMipmapNearest,
	NearestMipmapLinear,
	LinearMipmapLinear,
} SceneSamplerFilterType;


struct SceneCamera
{
	glm::mat4 mViewProj;
	glm::mat4 mViewInverse;
	glm::mat4 mProjInverse;
};

// using unsigned int instead of the much more natural, size_t since optix takes unsigned int, and it is 
// convenient to just copy the vector of struct over to the device instead of going through each struct
// and assigning a static_cast<unsigned int> for that member for the optix struct. 
struct SceneImage
{
	std::vector<glm::vec4> mPixels;
	unsigned int mWidth = 1;
	unsigned int mHeight = 1;
};

struct SceneSampler
{
	SceneSamplerFilterType mMinFilter;
	SceneSamplerFilterType mMagFilter;
	SceneSamplerWrapMode mWrapModeS;
	SceneSamplerWrapMode mWrapModeT;
};

struct SceneTexture
{
	unsigned int mImageIndex;
	unsigned int mSamplerIndex;
};

struct SceneMaterial
{
	glm::vec4 mBaseColorFactor = glm::vec4(1, 1, 1, 1);
	glm::vec4 mEmissiveFactor = glm::vec4(0, 0, 0, 1);
	glm::vec4 mTransmissionMetalRoughFactorIOR = glm::vec4(0, 1, 1, 1.5);
	glm::uvec4 mBaseColorNormalMetalRoughEmissiveTextureIndex = glm::uvec4(0, 0, 0, 0);
	glm::uvec4 mTransmissionTetureIndex = glm::uvec4(0, 0, 0, 0);
};

struct SceneVertex
{
	glm::vec4 mTangent;
	glm::vec4 mNormal;
	glm::vec4 mUV0;
};

struct SceneTriangle
{
	glm::vec3 mNormal;
	float mArea;
};

struct SceneLight
{
	glm::vec4 mPosition;
	glm::vec4 mDirection;
	glm::vec4 mIntensity;
	glm::vec4 mRadiusInnerOuterAngleType;
};

struct ScenePrimitive
{
	std::vector<glm::vec3> mPositions;
	std::vector<glm::uvec3> mIndices;
	std::vector<SceneVertex> mVertices;
	std::vector<SceneTriangle> mTriangles;

	std::vector<glm::vec3> mRandomPoints;
	glm::mat4 mXform;

	glm::uvec4 mMaterialIndexMeshEmitterIndex = glm::uvec4(0, UINT32_MAX, 0, 0);

	float GetProjectedArea(glm::vec3 direction);
};


class SceneScene
{
public:
	SceneScene(const char* path);
	~SceneScene();

	std::vector<unsigned int> mMeshEmitterIndices;
	std::vector<SceneImage> mImages;
	std::vector<SceneSampler> mSamplers;
	std::vector<SceneTexture> mTextures;
	std::vector<SceneMaterial> mMaterials;
	std::vector<ScenePrimitive> mPrimitives;
	std::vector<SceneCamera> mCameras;
	std::vector<SceneLight> mLights;
	std::vector<std::string> mCameraNames;
	std::vector<float> mCameraAspectRatios;

private:
	void PopulatePunctualLights(const cgltf_data* gltf);
	void PopulateCameras(const cgltf_data* gltf);
	void PopulatePrims(const cgltf_data* gltf);
	void PopulateImages(const cgltf_data* gltf);
	void PopulateSamplers(const cgltf_data* gltf);
	void PopulateTextures(const cgltf_data* gltf);
	void PopulateMats(const cgltf_data* gltf);

	float ParseRadiusInJson(const char* data);
	
};