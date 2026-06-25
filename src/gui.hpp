#pragma once

struct SDL_Window;
struct SDL_Renderer;
union SDL_Event;

#include <imgui.h>

class GUI
{
public:
	GUI(SDL_Window* window, SDL_Renderer* renderer);
	~GUI();

	void ProcessEvent(SDL_Event* event);
	void Iterate();

	size_t GetMaxBounces() const;
	size_t GetMaxSamples() const;
	size_t GetRenderWidth(float aspect_ratio) const;
	size_t GetRenderHeight() const;
	size_t GetSelectedCameraIndex() const;
	size_t GetGetSelectedRenderMode() const;
	glm::vec4 GetBackgroundColor() const;

	void SetCameraNames(const std::vector<std::string>& names);
	void SetRenderingStarted(bool started);

private:
	std::vector<std::string> mCameraNames = {};
	int mSelectedRenderMode = 0;
	int mSelectedCameraIndex = 0;
	bool mShouldStartRaytracing = false;
	int mMaxSamples = 16;
	int mMaxBounces = 0;
	int mRenderTargetHeight = 1080;
	std::string file_path = {};
	bool mRenderingStarted = false;
	bool mCPUShading = false;

	glm::vec4 mBackgroundColor = glm::vec4(1, 1, 1, 1);

	SDL_Renderer* mRenderer = nullptr;
};