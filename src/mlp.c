#include <stdlib.h>
#include "../Include/mlp.h"

float rand_weight(void)
{
    return ((float)rand() / (float)RAND_MAX) - 0.5f;
}

void init_random(perceptron *p)
{
    for (int i = 0; i < p->dim; i++)
    {
        p->w[i] = rand_weight();
    }
    p->b = rand_weight();
}

mlp *create_mlp(const int *sizes, int nb_sizes, float lr)
{
    if (sizes == NULL || nb_sizes < 2)
        return NULL;

    for (int i = 0; i < nb_sizes; i++)
    {
        if (sizes[i] <= 0)
            return NULL;
    }

    // 1. Allocation de la structure principale
    mlp *network = malloc(sizeof(mlp));
    if (network == NULL)
        return NULL;

    network->nb_layers = nb_sizes - 1;
    network->lr = lr;
    network->layers = NULL; // Sécurité pour free_mlp

    // 2. Allocation du tableau de couches
    network->layers = malloc(network->nb_layers * sizeof(layer));
    if (network->layers == NULL)
    {
        free_mlp(network);
        return NULL;
    }

    // Initialisation des couches à NULL avant d'allouer les neurones
    for (int l = 0; l < network->nb_layers; l++)
    {
        network->layers[l].nb_neurons = 0;
        network->layers[l].neurons = NULL;
    }

    // 3. Remplissage de chaque couche
    for (int l = 0; l < network->nb_layers; l++)
    {
        int nb_inputs = sizes[l];
        int nb_neurons = sizes[l + 1];

        network->layers[l].nb_neurons = nb_neurons;
        network->layers[l].neurons = malloc(nb_neurons * sizeof(perceptron *));
        if (network->layers[l].neurons == NULL)
        {
            free_mlp(network);
            return NULL;
        }

        // Initialisation des pointeurs de neurones à NULL
        for (int n = 0; n < nb_neurons; n++)
        {
            network->layers[l].neurons[n] = NULL;
        }

        // Création de chaque neurone de la couche l
        for (int n = 0; n < nb_neurons; n++)
        {
            network->layers[l].neurons[n] = creation_p(nb_inputs, lr);
            if (network->layers[l].neurons[n] == NULL)
            {
                free_mlp(network);
                return NULL;
            }
            init_random(network->layers[l].neurons[n]);
        }
    }

    return network;
}

void free_mlp(mlp *network)
{
    if (network == NULL)
        return;

    if (network->layers != NULL)
    {
        for (int l = 0; l < network->nb_layers; l++)
        {
            if (network->layers[l].neurons != NULL)
            {
                for (int n = 0; n < network->layers[l].nb_neurons; n++)
                {
                    liberation_p(network->layers[l].neurons[n]); // Remplace par le nom de ta fonction de free
                }
                free(network->layers[l].neurons);
            }
        }
        free(network->layers);
    }

    free(network);
}



float mlp_predict(const mlp *network, const float *x){
    float *predict;
    predict = malloc(sizeof(float) * network->layers[0].nb_neurons);
    for(int i = 0; i < network->layers[0].nb_neurons; i++){
        predict[i] = prediction(&network->layers[0].neurons[0][i], x);




    }


    for (int i = 0; i < network->nb_layers; i++){
        for(int j = 0; j < network->layers[i].nb_neurons; j++){
            predict = malloc(sizeof(float) * network->layers[i].nb_neurons);



        } 









    }



}