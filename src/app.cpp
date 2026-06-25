#include "app.hpp"
#include "gui.hpp"
#include "utils.hpp"
#include "events.hpp"
#include "scene.hpp"
#include "optix_raytracer.hpp"

#include <cgltf.h>
#include <imgui.h>
#include <thread>

App::App(SDL_Window* window, SDL_Renderer* renderer) : mWindow(window), mRenderer(renderer)
{
	mGUI = std::make_unique<GUI>(window, renderer);
}

App::~App()
{
	SDL_DestroyTexture(mFinalRenderTargetTexture);

	mFinalRenderTargetPixels.reset();
	mFinalRenderTargetPixelsSize = 0;
}

void App::ProcessEvent(SDL_Event* event)
{
	bool sdl_result = true;

	mGUI->ProcessEvent(event);

	ImGuiIO& io = ImGui::GetIO();

	if (event->type == SDL_EVENT_KEY_DOWN && !io.WantCaptureKeyboard)
	{
		if (event->key.key == SDLK_ESCAPE)
		{
			SDL_CHECK(SDL_PushEvent(&events.StopRender));
		}
	}
	else if (event->type == events.FileOpen.type)
	{
		auto path = reinterpret_cast<const char*>(event->user.data1);

		scene = std::make_unique<SceneScene>(path);
		this->path = std::string(path);
		this->mGUI->SetCameraNames(scene->mCameraNames);
	}
	else if (event->type == events.RenderDimsChanged.type)
	{
		mShouldRecreateRenderResources = true;
	}
	else if (event->type == events.StartRender.type)
	{
		if (scene != nullptr)
		{
			size_t image_width = mGUI->GetRenderWidth(scene->mCameraAspectRatios.at(mGUI->GetSelectedCameraIndex()));
			RecreateFinalRenderTarget(image_width);

			size_t render_mode = mGUI->GetGetSelectedRenderMode();
			if (render_mode == 0)
			{
				std::thread(&optix_raytrace_spectral, scene.get(), image_width, mGUI->GetRenderHeight(), mGUI->GetSelectedCameraIndex(), mGUI->GetMaxSamples(), mGUI->GetMaxBounces(), mGUI->GetBackgroundColor(), std::ref(mShouldStopRendering), mFinalRenderTargetPixels.get()).detach();
			}
			else if (render_mode == 1)
			{
				std::thread(&optix_raytrace_rgb, scene.get(), image_width, mGUI->GetRenderHeight(), mGUI->GetSelectedCameraIndex(), mGUI->GetMaxSamples(), mGUI->GetMaxBounces(), mGUI->GetBackgroundColor(), std::ref(mShouldStopRendering), mFinalRenderTargetPixels.get()).detach();
			}
			SDL_CHECK(SDL_PushEvent(&events.RenderStarted));
		}
	}
	else if (event->type == events.RenderStarted.type)
	{
		std::println("render started");
		mIsRendering = true;
		mGUI->SetRenderingStarted(mIsRendering);
	}
	else if (event->type == events.StopRender.type)
	{
		std::println("stop render");
		if (mIsRendering)
		{
			mShouldStopRendering.store(true, std::memory_order_relaxed);
		}
	}
	else if (event->type == events.RenderStopped.type)
	{
		std::println("render stopped");
		mShouldStopRendering.store(false, std::memory_order_relaxed);
		mIsRendering = false;
		mGUI->SetRenderingStarted(mIsRendering);
	}
}

void App::Iterate()
{
	bool sdl_result = true;

	if (mIsRendering && mFinalRenderTargetTexture != nullptr && mFinalRenderTargetPixelsSize > 0)
	{
		float* mPixels = nullptr;
		int pitch = 0;
		SDL_CHECK(SDL_LockTexture(mFinalRenderTargetTexture, nullptr, reinterpret_cast<void**>(&mPixels), &pitch));

		std::memcpy(mPixels, mFinalRenderTargetPixels.get(), mFinalRenderTargetPixelsSize);

		SDL_UnlockTexture(mFinalRenderTargetTexture);
	}

	if (scene != nullptr && mFinalRenderTargetTexture != nullptr)
	{
		size_t image_width = mGUI->GetRenderWidth(scene->mCameraAspectRatios.at(mGUI->GetSelectedCameraIndex()));
		SDL_CHECK(SDL_SetRenderLogicalPresentation(mRenderer, static_cast<int>(image_width), static_cast<int>(mGUI->GetRenderHeight()), SDL_LOGICAL_PRESENTATION_LETTERBOX));
		SDL_CHECK(SDL_RenderTexture(mRenderer, mFinalRenderTargetTexture, nullptr, nullptr));
		SDL_CHECK(SDL_SetRenderLogicalPresentation(mRenderer, static_cast<int>(image_width), static_cast<int>(mGUI->GetRenderHeight()), SDL_LOGICAL_PRESENTATION_DISABLED));
	}
	mGUI->Iterate();
}

void App::RecreateFinalRenderTarget(size_t image_width)
{
	bool sdl_result = true;

	SDL_DestroyTexture(mFinalRenderTargetTexture);
	mFinalRenderTargetPixels.reset();
	mFinalRenderTargetPixelsSize = 0;

	mFinalRenderTargetTexture = SDL_CreateTexture(mRenderer, SDL_PIXELFORMAT_RGBA128_FLOAT, SDL_TEXTUREACCESS_STREAMING, static_cast<int>(image_width), static_cast<int>(mGUI->GetRenderHeight()));
	mFinalRenderTargetPixels = std::make_unique<glm::vec4[]>(image_width * mGUI->GetRenderHeight());
	mFinalRenderTargetPixelsSize = image_width * mGUI->GetRenderHeight() * sizeof(glm::vec4);
	SDL_CHECK(SDL_SetTextureScaleMode(mFinalRenderTargetTexture, SDL_SCALEMODE_PIXELART));
}
