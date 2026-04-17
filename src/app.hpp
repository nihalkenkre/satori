#pragma once

struct cgltf_data;

class GUI;
class SceneScene;

class App
{
public:
	App(SDL_Window* window, SDL_Renderer* renderer);
	~App();

	void ProcessEvent(SDL_Event* event);
	void Iterate();

	SDL_Window* mWindow = nullptr;
	SDL_Renderer* mRenderer = nullptr;

private:
	void RecreateFinalRenderTarget(size_t image_width);

	std::unique_ptr<GUI> mGUI = nullptr;
	SDL_Texture* mFinalRenderTargetTexture = nullptr;
	std::unique_ptr<glm::vec4[]> mFinalRenderTargetPixels = nullptr;
	size_t mFinalRenderTargetPixelsSize = 0;
	std::atomic<bool> mShouldStopRendering = std::atomic<bool>(false);
	bool mIsRendering = false;
	bool mShouldRecreateRenderResources = false;

	std::string path;
	std::unique_ptr<SceneScene> scene;
};
