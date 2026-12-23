# Simulación de la antena LoRa (915 MHz)

![Patrón y campo](antena_lora.png)

`mom.py` (método de momentos de hilo fino) · `antena_lora.py` (modelo y variantes) · `dibujar.py` (figura y `campo_lora.npz`).

- **Verificado:** el dipolo de media onda da 2,17 dBi (teoría 2,15) y la potencia se conserva (1,000).
- **Calculado:** con las medidas supuestas (Ø5,4 × 17 mm, 12 vueltas, 184 mm de hilo contando pata y brazo) la resonancia cae cerca de 740 MHz. A 915 MHz entra alrededor del 1 % de la potencia sobre 50 Ω: unos 17 a 19 dB de pérdida.
- Con el mismo paso, 12,5–13 mm de alto resuenan a 915 MHz con la OBCC sola. La PDS y los sensores vuelven a desafinarla: hace falta ajustar la red pi (R3, R4, R5) con VNA.
- La forma de la radiación es casi igual en todas direcciones: de −2,6 a 1,4 dBi en el horizonte.
- **Supuesto o ausente:** medidas de la antena, FR4, PETG, batería, tornillos y cables. La resistencia es baja (5 a 50 Ω), así que el desajuste exacto cambia con el modelo. Nada está medido.
