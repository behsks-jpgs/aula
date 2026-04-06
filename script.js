async function treinarEPreverSalario() {

    // Pegando elementos da tela
    const textoStatus = document.getElementById("status");
    const textoResultado = document.getElementById("resultado");

    // Pegando valor digitado pelo usuário
    const anosDigitados = Number(document.getElementById("anosExp").value);

    if (isNaN(anosDigitados) || anosDigitados < 0) {
        alert("Digite um número válido de anos de experiência!");
        return;
    }

    textoStatus.innerText = "Status: Treinando a IA...";

    // =========================
    // 1. CRIAR O MODELO (neurônio)
    // =========================
    const modeloSalario = tf.sequential();
    modeloSalario.add(tf.layers.dense({
        units: 1,
        inputShape: [1]
    }));

    // =========================
    // 2. COMPILAR O MODELO
    // =========================
    modeloSalario.compile({
        loss: 'meanSquaredError',
        optimizer: 'sgd'
    });

    // =========================
    // 3. DADOS DE TREINO
    // X = anos de experiência
    // Y = salário em milhares de reais
    // =========================
    const dadosEntrada = tf.tensor2d([1, 2, 3, 4, 5], [5, 1]);
    const dadosSaida = tf.tensor2d([30, 35, 40, 45, 50], [5, 1]); // salário estimado em mil

    // =========================
    // 4. TREINAMENTO
    // =========================
    await modeloSalario.fit(dadosEntrada, dadosSaida, {
        epochs: 300
    });

    textoStatus.innerText = "Status: IA treinada!";

    // =========================
    // 5. PREVISÃO
    // =========================
    const previsao = modeloSalario.predict(
        tf.tensor2d([anosDigitados], [1, 1])
    );

    const salarioPrevisto = previsao.dataSync()[0];

    // Mostrando resultado na tela
    textoResultado.innerText =
        "Salário Estimado: R$ " + salarioPrevisto.toFixed(2) + " mil";
}