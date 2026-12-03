# grid_search.py

from itertools import product

import numpy as np

from si.model_selection.split import k_fold


def grid_search_cv(
    model,
    dataset,
    hyperparameter_grid,
    scoring=None,
    cv=5,
    seed=None
):
    """
    Faz grid search com k-fold cross validation.

    model pode ser:
    - um modelo já construído;
    - uma função builder que recebe os hiperparâmetros
      e devolve um modelo novo.

    dataset deve ser apenas o conjunto de treino.
    O conjunto de teste não deve ser usado aqui.

    hyperparameter_grid é um dicionário do tipo:
    {
        "learning_rate": [0.001, 0.01],
        "n_hidden": [2, 4, 16]
    }

    Devolve um dicionário com:
    - hyperparameters: lista com todas as configurações testadas;
    - scores: score médio de cada configuração;
    - best_hyperparameters: melhor configuração encontrada;
    - best_score: melhor score médio encontrado.
    """
    # Cria os folds apenas uma vez.
    # Assim, todas as configurações são avaliadas nos mesmos folds.
    folds = k_fold(
        dataset,
        cv=cv,
        seed=seed,
        shuffle=True
    )

    # Guarda os nomes dos hiperparâmetros.
    hyperparameter_names = list(hyperparameter_grid.keys())

    # Guarda os valores possíveis de cada hiperparâmetro.
    hyperparameter_values = list(hyperparameter_grid.values())

    # Lista com todas as configurações testadas.
    hyperparameters = []

    # Lista com o score médio de cada configuração.
    scores = []

    # Gera todas as combinações possíveis do grid.
    for combination in product(*hyperparameter_values):
        # Associa cada valor ao respetivo nome de hiperparâmetro.
        configuration = dict(
            zip(
                hyperparameter_names,
                combination
            )
        )

        # Lista com os scores obtidos em cada fold.
        fold_scores = []

        # Treina e avalia um modelo novo em cada fold.
        for train_dataset, validation_dataset in folds:
            # Se model for uma função builder,
            # cria um modelo novo com os hiperparâmetros atuais.
            if callable(model):
                current_model = model(**configuration)

            # Se model já for um modelo construído,
            # usa esse modelo.
            else:
                current_model = model

            # Treina o modelo apenas com os dados de treino do fold.
            current_model.fit(train_dataset)

            # Se não for fornecida uma scoring function,
            # usa o método score do próprio modelo.
            if scoring is None:
                fold_score = current_model.score(validation_dataset)

            # Se for fornecida uma scoring function,
            # usa essa função para avaliar o modelo.
            else:
                fold_score = scoring(
                    current_model,
                    validation_dataset
                )

            # Guarda o score obtido neste fold.
            fold_scores.append(fold_score)

        # Calcula o score médio dos k folds.
        mean_score = np.mean(fold_scores)

        # Guarda a configuração e o respetivo score médio.
        hyperparameters.append(configuration)
        scores.append(mean_score)

    # Encontra o índice da configuração com maior score médio.
    best_index = int(np.argmax(scores))

    # Devolve os resultados do grid search.
    return {
        "hyperparameters": hyperparameters,
        "scores": scores,
        "best_hyperparameters": hyperparameters[best_index],
        "best_score": scores[best_index]
    }