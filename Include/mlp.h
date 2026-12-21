#ifndef MLP_H
#define MLP_H

#include "perceptron.h"
#include "dataset.h"

// Une couche = un tableau dynamique de pointeurs vers des perceptrons
typedef struct {
    int nb_neurons;       // Nombre de neurones dans cette couche
    perceptron **neurons; // Tableau de nb_neurons perceptrons
} layer;

// Le réseau = un tableau dynamique de couches
typedef struct {
    int nb_layers;        // Nombre total de couches (cachées + sortie)
    float lr;             // Taux d'apprentissage
    layer *layers;        // Tableau de nb_layers couches
} mlp;

typedef struct{
    float **output;
    int nb_layers;


}forward;



mlp *create_mlp(const int *sizes, int nb_sizes, float lr);
void free_mlp(mlp *network);


// Prototype à ajouter dans Include/mlp.h :
float mlp_predict(const mlp *network, const float *x);
void mlp_maj(forward *fwd, float **delta, mlp *network, const float *x, const float label);
void mlp_entrainement(mlp *network, data *data, int nb_epoque);
float mlp_accuracy(const mlp *network, data data);
void mlp_remplirMatrice(data data, matrice *matrice, const mlp *network, int classe_positive);

#endif