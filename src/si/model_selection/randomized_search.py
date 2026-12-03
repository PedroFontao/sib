# randomized_search.py

import numpy as np

from si.model_selection.split import k_fold


def log_uniform(low, high):
    """
    Devolve uma função que amostra valores numa escala logarítmica.

    É útil para hiperparâmetros como learning_rate,
    porque os valores relevantes podem variar em ordens de grandeza.

    Exemplo:
    log_uniform(1e-4, 1e-1)
    pode devolver valores entre 0.0001 e 0.1.
    """
    def sampler(rng):
        # Amostra o expoente entre log10(low) e log10(high).
        exponent = rng.uniform(
            np.log10(low),
            np.log10(high)
        )

        # Converte o expoente novamente para um valor normal.
        return 10 ** exponent

    # Devolve a função que faz a amostragem.
    return sampler


def randomized_search_cv(
    model,
    dataset,
    hyperparameter_distributions,
    scoring=None,
    cv=5,
    n_iter=10,
    seed=None
):
    """
    Faz randomized search com k-fold cross validation.

    model pode ser:
    - um modelo já construído;
    - uma função builder que recebe os hiperparâmetros
      e devolve um modelo novo.

    dataset deve ser apenas o conjunto de treino.
    O conjunto de teste não deve ser usado aqui.

    hyperparameter_distributions é um dicionário do tipo:
    {
        "learning_rate": log_uniform(1e-4, 1e-1),
        "batch_size": [8, 16, 32, 64],
        "epochs": [50, 100, 200]
    }

    Devolve um dicionário com:
    - hyperparameters: lista com as configurações testadas;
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

    # Cria o gerador aleatório com a seed fornecida.
    rng = np.random.default_rng(seed)

    # Guarda os nomes dos hiperparâmetros.
    hyperparameter_names = list(hyperparameter_distributions.keys())

    # Guarda as distribuições ou listas de valores.
    hyperparameter_distributions_values = list(
        hyperparameter_distributions.values()
    )

    # Lista com as configurações testadas.
    hyperparameters = []

    # Lista com o score médio de cada configuração.
    scores = []

    # Repete o processo n_iter vezes.
    for _ in range(n_iter):
        # Dicionário que vai guardar os hiperparâmetros desta configuração.
        configuration = {}

        # Amostra um valor para cada hiperparâmetro.
        for name, distribution in zip(
            hyperparameter_names,
            hyperparameter_distributions_values
        ):
            # Se a distribuição for uma função,
            # chama-a com o gerador aleatório.
            if callable(distribution):
                configuration[name] = distribution(rng)

            # Se for uma lista,
            # escolhe um valor aleatório dessa lista.
            else:
                configuration[name] = rng.choice(distribution)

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

    # Devolve os resultados do randomized search.
    return {
        "hyperparameters": hyperparameters,
        "scores": scores,
        "best_hyperparameters": hyperparameters[best_index],
        "best_score": scores[best_index]
    }