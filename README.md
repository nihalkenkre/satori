# Satori

A path tracer following the workflow mentioned at [PBR without the (brdf/pdf)](https://nihalkenkre.github.io/pbr_without_brdf_pdf).

This uses the Optix API essentially using the graphics card like a little render farm.

This project is a distillation of [chizen-rs](https://www.github.com/nihalkenkre/chizen-rs) and [chizen](https://www.github.com/nihalkenkre/chizen), which are based on Vulkan + Slang.

## Code Layout

`SDL` framework is used for application lifetime, events.

`App` handles user input events, app generated events, creating resources.

`GUI` gives the user controls for choosing the number of samples, maximum bounces, output render size...

`Scene` imports the gltf and keeps the data ready for render launches. 

`optix_raytracer` first copies the scene data to the GPU memory and runs the optix code and then writes the pixels to a buffer which is then streamed into a `SDL_Texture` and rendered to the `SDL_Window`.

## Lighting
The triangle primitives intersections are handled when the `closest hit` shader is called.

To get diffuse lighting from a punctual light, the shadow ray is cast towards the sphere representing the light source. If no geometry is hit along the way then the point is lit.  

To get diffuse lighting from a mesh emitter, the shadow ray is cast towards a random point on mesh emitter surface. If there is a hit and if the hit object matches the mesh emitter then the point is lit by the mesh emitter.

Lighting is brigther/saturated than the Blender output in some scenes, which needs investigation.

## Limitations
### Speculars missing for punctual lights.
Because of the workflow used, speculars get calculated when the reflected ray hits an object, and the object emission is added if any. Since punctual lights have no area, a ray cannot hit them.

### Emissive materials should have uniform emission.
The random points to be sampled on emissive materials are distributed only by triangle area, and not triangle emission.

### Transmission materials look funky/black/murky near the edges where the refracting faces are normal to the line of sight.
The backfacing (exiting) polygons need special care in optix. This was not needed in Vulkan + Slang + Spir-V. e.g. Cornell Box screenshots.

### Apply transforms before exporting to GLTF.
Limitation or feature, this eliminates matrix calculations to get the world space TBN matrix, since the vectors are already in "world" space. The random points generated on the mesh emitter are generated in object space, and they dont need to be transformed to world space for lighting calculations.

### Light leaking.
There is light leaking in some scenes, since the objects that should have been water tight, are not water tight, and Optix has no guarantees for trace hit reporting when two GASes are close to each other.

## Screenshots
|                         | Satori                      | Blender                             |
| ----------------------- | --------------------------- | ----------------------------------- |
| Breakfast Room 0        | [link](screenshots/0_0.jpg) | [link](screenshots/0_0_blender.jpg) |
| Breakfast Room 1        | [link](screenshots/0_1.jpg) | [link](screenshots/0_1_blender.jpg) |
| Breakfast Room 2        | [link](screenshots/0_2.jpg) | [link](screenshots/0_2_blender.jpg) |
| Beautiful Game          | [link](screenshots/1.jpg)   |                                     |
| Cornell Box             | [link](screenshots/2.jpg)   | [link](screenshots/2_blender.jpg)   |
| Metal and Glass Dragons | [link](screenshots/3.jpg)   | [link](screenshots/3_blender.jpg)   |
| Emissive Test           | [link](screenshots/4.jpg)   | [link](screenshots/4_blender.jpg)   |
| Flight Helmet           | [link](screenshots/5.jpg)   |
| Glass and Candle        | [link](screenshots/6.jpg)   | [link](screenshots/6_blender.jpg)   |
| Helmets                 | [link](screenshots/7.jpg)   |                                     |
| Horse Statue            | [link](screenshots/8.jpg)   |                                     |
| Living Room             | [link](screenshots/9.jpg)   | [link](screenshots/9_blender.jpg)   |
| Mosquito in Amber       | [link](screenshots/10.jpg)  | [link](screenshots/10_blender.jpg)  |
| Salle de Bain           | [link](screenshots/11.jpg)  | [link](screenshots/11_blender.jpg)  |
| San Miguel 0            | [link](screenshots/12.jpg)  |                                     |
| San Miguel 1            | [link](screenshots/13.jpg)  |                                     |
| San Miguel 2            | [link](screenshots/14.jpg)  |                                     |
| Transmission Roughness  | [link](screenshots/15.jpg)  | [link](screenshots/15_blender.jpg)  |
| Transmission Test       | [link](screenshots/16.jpg)  | [link](screenshots/16_blender.jpg)  |
| Transmission Thin Wall  | [link](screenshots/17.jpg)  | [link](screenshots/17_blender.jpg)  |

## Depends on
- cgltf
- glm
- imgui
- imguifiledialog
- SDL
- stb

## References
[Raytracing in One Weekend](http://raytracing.github.io)  
[Physically Based Rendering](http://www.pbr-book.org/4ed/contents)  
[This answer on Stack Exchange](https://computergraphics.stackexchange.com/questions/5152/progressive-path-tracing-with-explicit-light-sampling/5153#5153)  
[Sampling Microfacet BRDF](https://agraphicsguynotes.com/posts/sample_microfacet_brdf/)  
[Shaders Monthly Series](https://www.youtube.com/playlist?list=PL8vNj3osX2PzZ-cNSqhA8G6C1-Li5-Ck8)