# Выборочное удаление объектов из видео

А. К. Мирошниченко и П. И. Ибрагимов · НИТУ «МИСиС»

[Статья](article.tex) · [Сборки PDF](https://github.com/r0shn1ch/cv_article/actions/workflows/build.yml) · [Датасет на Hugging Face](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects) · [Примеры](dataset/) · [Алгоритмы](method/) · [Измерения](measurements/scores.csv)

Исследуется восстановление части объекта, которую закрывает удаляемый предмет. На 50 записях VORD полная система снизила среднюю абсолютную ошибку в маске на 28,39 % относительно CASPER-Wan. В 46 из 50 записей ошибка уменьшилась. В эксперименте с управляемым перекрытием проверены 36 пар с общей сценой и 104 варианта положения экрана.

![Влияние доступных кадров на результат](constant_input.png)

Слева показан общий центральный кадр и эталон. Справа приведены результаты CASPER-Wan при полном перекрытии объекта в 28 и 33 кадрах из 33.

[Реальная съёмка и маски](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects/tree/main/real) · [Управляемые перекрытия](https://huggingface.co/datasets/r0shn1ch/cv-article-remove-objects/tree/main/controls)

Для локальной сборки выполните `tectonic article.tex`. В Actions выберите успешный запуск Build и файл article.pdf. Шаблон и пример взяты из [репозитория кафедры](https://github.com/sadekovlar/misis-article-latex) и распространяются по LPPL 1.3c.

Для проверки сводных чисел VORD установите NumPy и выполните `python verify_results.py`. Веса и исходные видеозаписи VORD в репозиторий не включены.
