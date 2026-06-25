#include "gui.hpp"
#include "utils.hpp"
#include "events.hpp"

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_sdlrenderer3.h>
#include <ImGuiFileDialog.h>

GUI::GUI(SDL_Window* window, SDL_Renderer* renderer) : mRenderer(renderer)
{
	ImGui::CreateContext();
	ImGui_ImplSDL3_InitForSDLRenderer(window, renderer);
	ImGui_ImplSDLRenderer3_Init(renderer);

	mCameraNames.push_back("None");
}

GUI::~GUI()
{
	ImGui_ImplSDLRenderer3_Shutdown();
	ImGui_ImplSDL3_Shutdown();
	ImGui::DestroyContext();
}

void GUI::ProcessEvent(SDL_Event* event)
{
	ImGui_ImplSDL3_ProcessEvent(event);
}

void GUI::Iterate()
{
	bool sdl_result = true;

	ImGui_ImplSDL3_NewFrame();
	ImGui_ImplSDLRenderer3_NewFrame();
	ImGui::NewFrame();

	ImGui::Begin("Awesome Panel");
	ImGui::Text("Frame time: %0.3f ms", 1000.f / ImGui::GetIO().Framerate);
	ImGui::BeginDisabled(mRenderingStarted);

	ImGui::Checkbox("CPU Shading", &mCPUShading);
	if (ImGui::Button("Load GLTF"))
	{
		IGFD::FileDialogConfig config;
		config.path = ".";

		ImGuiFileDialog::Instance()->OpenDialog("GLTFDlg", "Choose GLTF File", mCPUShading == true ? ".gltf" : ".glb,.gltf", config);
	}

	if (ImGuiFileDialog::Instance()->Display("GLTFDlg"))
	{
		if (ImGuiFileDialog::Instance()->IsOk())
		{
			file_path = ImGuiFileDialog::Instance()->GetFilePathName();

			events.FileOpen.user.data1 = reinterpret_cast<void*>((char*)file_path.c_str());
			SDL_CHECK(SDL_PushEvent(&events.FileOpen));
		}

		ImGuiFileDialog::Instance()->Close();
	}

	ImVec2 center = ImGui::GetMainViewport()->GetCenter();
	ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));

	if (ImGui::BeginPopupModal("Reload Scene", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
	{
		ImGui::Text("The loaded file should be an ASCII GLTF file...");
		ImGui::Separator();

		if (ImGui::Button("Ok"))
			ImGui::CloseCurrentPopup();

		ImGui::EndPopup();
	}

	if (ImGui::Button("Reload Scene"))
	{
		if (!file_path.empty())
		{
			if (mCPUShading && file_path.ends_with("glb"))
			{
				ImGui::OpenPopup("Reload Scene");
			}
			else
			{
				events.FileOpen.user.data1 = reinterpret_cast<void*>((char*)file_path.c_str());
				SDL_CHECK(SDL_PushEvent(&events.FileOpen));
			}
		}
	}

	if (ImGui::DragInt("Render Height", &mRenderTargetHeight))
	{
		mRenderTargetHeight = std::clamp(mRenderTargetHeight, 1, 8192);

		SDL_CHECK(SDL_PushEvent(&events.RenderDimsChanged));
	}

	if (ImGui::DragInt("Num Samples", &mMaxSamples))
	{
		if (mMaxSamples <= 0)
		{
			mMaxSamples = 1;
		}
	}

	if (ImGui::DragInt("Num Bounces", &mMaxBounces))
	{
		if (mMaxBounces < 0)
		{
			mMaxBounces = 0;
		}
	}

	if (mCameraNames.size() > 0)
	{
		const char* mSelectedCameraName = mCameraNames[mSelectedCameraIndex].c_str();
		if (ImGui::BeginCombo("Cameras", mSelectedCameraName))
		{
			for (int c = 0; c < mCameraNames.size(); ++c)
			{
				bool is_selected = mSelectedCameraIndex == c;
				if (ImGui::Selectable(std::string(mCameraNames[c]).append("##").append(std::to_string(c)).c_str(), is_selected))
					mSelectedCameraIndex = c;

				if (is_selected)
					ImGui::SetItemDefaultFocus();
			}
			ImGui::EndCombo();
		}
		ImGui::Spacing();
	}

	ImGui::ColorPicker4("Background Color", reinterpret_cast<float*>(&mBackgroundColor));

	const char* render_modes[] = { "Spectral", "RGB" };
	if (ImGui::BeginCombo("Mode", render_modes[mSelectedRenderMode]))
	{
		for (int r = 0; r < IM_ARRAYSIZE(render_modes); ++r)
		{
			bool is_selected = mSelectedRenderMode == r;
			if (ImGui::Selectable(render_modes[r], is_selected))
				mSelectedRenderMode = r;

			if (is_selected)
				ImGui::SetItemDefaultFocus();
		}

		ImGui::EndCombo();
	}

	if (ImGui::Button("Render"))
	{
		SDL_CHECK(SDL_PushEvent(&events.StartRender));
	}

	ImGui::EndDisabled();
	ImGui::End();
	ImGui::Render();

	ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), mRenderer);

	ImGui::EndFrame();
}

size_t GUI::GetMaxBounces() const
{
	return static_cast<size_t>(mMaxBounces);
}

size_t GUI::GetMaxSamples() const
{
	return static_cast<size_t>(mMaxSamples);
}

size_t GUI::GetRenderWidth(float aspect_ratio) const
{
	return static_cast<size_t>(mRenderTargetHeight * aspect_ratio);
}

size_t GUI::GetRenderHeight() const
{
	return static_cast<size_t>(mRenderTargetHeight);
}

size_t GUI::GetSelectedCameraIndex() const
{
	return static_cast<size_t>(mSelectedCameraIndex);
}

size_t GUI::GetGetSelectedRenderMode() const
{
	return mSelectedRenderMode;
}

glm::vec4 GUI::GetBackgroundColor() const
{
	return mBackgroundColor;
}

void GUI::SetCameraNames(const std::vector<std::string>& names)
{
	mCameraNames.clear();

	for (const auto& name : names)
	{
		mCameraNames.push_back(name);
	}

	if (mCameraNames.size() <= mSelectedCameraIndex)
	{
		mSelectedCameraIndex = 0;
	}
}

void GUI::SetRenderingStarted(bool started)
{
	mRenderingStarted = started;
}
