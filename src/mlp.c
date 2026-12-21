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

float mlp_predict(const mlp *network, const float *x)
{
    if (network == NULL || x == NULL)
        return 0.0f;
    float *predict, *sortie;
    float resultat;
    predict = malloc(sizeof(float) * network->layers[0].nb_neurons);
    if (predict == NULL)
        return 0.0f;
    for (int i = 0; i < network->layers[0].nb_neurons; i++)
    {
        predict[i] = prediction(network->layers[0].neurons[i], x);
    }

    for (int i = 1; i < network->nb_layers; i++)
    {
        sortie = malloc(sizeof(float) * network->layers[i].nb_neurons);
        if (sortie == NULL)
        {
            free(predict); // Indispensable pour ne pas laisser de fuite mémoire
            return 0.0f;
        }
        for (int j = 0; j < network->layers[i].nb_neurons; j++)
        {
            sortie[j] = prediction(network->layers[i].neurons[j], predict);
        }
        free(predict);
        predict = sortie;
        // free(sortie);
    }
    resultat = predict[0];
    free(predict);
    return resultat;
}

void mlp_maj(forward *fwd, float **delta, mlp *network, const float *x, const float label)
{
    if (network == NULL || fwd == NULL || fwd->output == NULL || delta == NULL || x == NULL)
        return;

    float lr = network->lr;
    const float *entree = x;


    for (int i = 0; i < network->nb_layers; i++)
    {
        for (int j = 0; j < network->layers[i].nb_neurons; j++)
        {
            fwd->output[i][j] = prediction(network->layers[i].neurons[j], entree);
        }
        entree = fwd->output[i];
    }

    int last = network->nb_layers - 1;
    for (int i = 0; i < network->layers[last].nb_neurons; i++)
    {
        delta[last][i] = label - fwd->output[last][i];
    }

    for (int i = network->nb_layers - 2; i >= 0; i--)
    {
        for (int j = 0; j < network->layers[i].nb_neurons; j++)
        {
            float sum = 0.0f;
            for (int k = 0; k < network->layers[i + 1].nb_neurons; k++)
            {
                sum += network->layers[i + 1].neurons[k]->w[j] * delta[i + 1][k];
            }
            delta[i][j] = fwd->output[i][j] * (1.0f - fwd->output[i][j]) * sum;
        }
    }

    for (int i = 0; i < network->nb_layers; i++)
    {
        entree = (i == 0) ? x : fwd->output[i - 1];
        for (int j = 0; j < network->layers[i].nb_neurons; j++)
        {
            perceptron *p = network->layers[i].neurons[j];
            float step = lr * delta[i][j];
            for (int p_idx = 0; p_idx < p->dim; p_idx++)
            {
                p->w[p_idx] += step * entree[p_idx];
            }
            p->b += step;
        }
    }
}

void mlp_entrainement(mlp *network, data *data, int nb_epoque)
{
    if (network == NULL || data == NULL || nb_epoque < 1 || data->exemple == NULL ||
        network->layers == NULL || network->nb_layers < 1 ||
        network->layers[0].neurons[0]->dim != data->dim - 1)
    {
        return;
    }

    forward fwd;
    fwd.nb_layers = network->nb_layers;
    fwd.output = malloc(sizeof(float *) * network->nb_layers);
    float **delta = malloc(sizeof(float *) * network->nb_layers);

    if (fwd.output == NULL || delta == NULL)
    {
        free(fwd.output);
        free(delta);
        return;
    }

    for (int i = 0; i < network->nb_layers; i++)
    {
        fwd.output[i] = malloc(sizeof(float) * network->layers[i].nb_neurons);
        delta[i] = malloc(sizeof(float) * network->layers[i].nb_neurons);
        if (fwd.output[i] == NULL || delta[i] == NULL)
        {
            for (int j = 0; j <= i; j++)
            {
                free(fwd.output[j]);
                free(delta[j]);
            }
            free(fwd.output);
            free(delta);
            return;
        }
    }

    for (int epoch = 0; epoch < nb_epoque; epoch++)
    {
        melange(data);
        for (int i = 0; i < data->n; i++)
        {
            mlp_maj(&fwd, delta, network, data->exemple[i], data->exemple[i][data->dim - 1]);
        }
    }

    for (int i = 0; i < network->nb_layers; i++)
    {
        free(delta[i]);
        free(fwd.output[i]);
    }
    free(delta);
    free(fwd.output);
}

float mlp_accuracy(const mlp *network, data data)
{

    int nb_correcte = 0;
    if (data.exemple == NULL || data.n <= 0 || network == NULL || network->layers == NULL || network->nb_layers < 1 || network->layers[0].neurons[0]->dim != data.dim - 1)
    {
        printf("valeur d'entrée incorrecte\n");
        return -1;
    }
    for (int i = 0; i < data.n; i++)
    {
        float predict = mlp_predict(network, data.exemple[i]);
        int label = (int)(data.exemple[i][data.dim - 1] + 0.5f);
        if ((predict >= 0.5 && 1 == label) || (predict < 0.5 && 0 == label))
        {
            nb_correcte++;
        }
    }

    return (float)nb_correcte / data.n;
}

void mlp_remplirMatrice(data data, matrice *matrice, const mlp *network, int classe_positive)
{

    if (matrice == NULL || network == NULL || network->layers == NULL || network->nb_layers < 1 || data.exemple == NULL || data.n <= 0 || network->layers[0].neurons[0]->dim != data.dim - 1 || (classe_positive != 0 && classe_positive != 1))
    {
        fprintf(stderr, "Erreur : parametres invalides dans mlp_remplirMatrice.\n");
        return;
    }
    matrice->FN = 0;
    matrice->TN = 0;
    matrice->TP = 0;
    matrice->FP = 0;
    int label;
    float predic;

    for (int i = 0; i < data.n; i++)
    {
        label = (int)(data.exemple[i][data.dim - 1] + 0.5f);
        predic = mlp_predict(network, data.exemple[i]);
        int classe_predite = (predic >= 0.5f) ? 1 : 0;
        if (classe_predite == label && label == classe_positive)
            matrice->TP++;
        else if (classe_predite != label && label != classe_positive)
            matrice->FP++;
        else if (classe_predite != label && label == classe_positive)
            matrice->FN++;
        else
            matrice->TN++;
    }
}