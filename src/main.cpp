#include "app.hpp"
#include "utils.hpp"
#include "events.hpp"

#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv)
{
	std::println("Hello World");
	bool sdl_result = true;

	SDL_CHECK(SDL_Init(SDL_INIT_VIDEO));

	SDL_Window* window = SDL_CreateWindow("Satori", 1280, 720, SDL_WINDOW_RESIZABLE);
	SDL_CHECK(window);

	SDL_Renderer* renderer = SDL_CreateRenderer(window, nullptr);
	SDL_CHECK(renderer);

	static App app(window, renderer);
	*appstate = &app;

	SDL_ShowWindow(window);

	Events_Initialize();

	return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event)
{
	bool sdl_result = true;

	if (event->type == SDL_EVENT_QUIT)
	{
		SDL_CHECK(SDL_PushEvent(&events.StopRender));
		return SDL_APP_SUCCESS;
	}

	App* app = reinterpret_cast<App*>(appstate);
	app->ProcessEvent(event);

	return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void* appstate)
{
	bool sdl_result = true;

	App* app = reinterpret_cast<App*>(appstate);

	if (SDL_GetWindowFlags(app->mWindow) == SDL_WINDOW_MINIMIZED)
	{
		return SDL_APP_CONTINUE;
	}
	SDL_SetRenderDrawColor(app->mRenderer, 0, 0, 0, 255);
	SDL_RenderClear(app->mRenderer);

	app->Iterate();

	SDL_RenderPresent(app->mRenderer);

	return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result)
{
	SDL_DestroyRenderer(reinterpret_cast<App*>(appstate)->mRenderer);
	std::println("Bye World");
}
