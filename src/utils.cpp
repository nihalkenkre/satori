#include <cgltf.h>

glm::mat4 Utils_GetTransformForGLTFNode(const cgltf_node* node)
{
	glm::mat4 xform = glm::mat4(1.f);

	if (node == nullptr)
		return xform;

	if (node->has_matrix)
	{
		xform = glm::make_mat4(node->matrix);
	}
	else
	{
		if (node->has_translation)
		{
			xform = glm::translate(xform, glm::make_vec3(node->translation));
		}

		if (node->has_rotation)
		{
			auto rot_quat = glm::make_quat(node->rotation);
			xform = glm::rotate(xform, glm::angle(rot_quat), glm::axis(rot_quat));
		}

		if (node->has_scale)
		{
			xform = glm::scale(xform, glm::make_vec3(node->scale));
		}
	}

	xform *= Utils_GetTransformForGLTFNode(node->parent);

	return xform;
}

uint32_t taus_step(uint32_t& z, int S1, int S2, int S3, uint32_t M)
{
	uint32_t b = (((z << S1) ^ z) >> S2);
	return z = (((z & M) << S3) ^ b);
}

uint32_t lcg_step(uint32_t& z, uint32_t A, uint32_t C)
{
	return z = (A * z + C);
}

float HybridTaus(uint32_t rand_index, glm::uvec4* random_states)
{
	glm::uvec4 z = random_states[rand_index];
	float rand = 2.3283064365387e-10f * (taus_step(z.x, 13, 19, 12, 4294967294) ^
		taus_step(z.y, 2, 25, 4, 4294967288) ^
		taus_step(z.z, 3, 11, 17, 4294967280) ^
		lcg_step(z.w, 1664525, 1013904223));

	random_states[rand_index] = z;
	return rand;
}

uint32_t HybridTausUINT(uint32_t rand_index, glm::uvec4* random_states)
{
	glm::uvec4 z = random_states[rand_index];
	uint32_t rand = (taus_step(z.x, 13, 19, 12, 4294967294) ^
		taus_step(z.y, 2, 25, 4, 4294967288) ^
		taus_step(z.z, 3, 11, 17, 4294967280) ^
		lcg_step(z.w, 1664525, 1013904223));

	random_states[rand_index] = z;
	return rand;
}

float Halton(uint32_t base, uint32_t index)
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

