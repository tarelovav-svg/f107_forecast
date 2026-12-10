# f107_forecast
долгосрочный прогноз F10.7: разложение ряда на компоненты (STL или EMD), отдельная модель LSTM + multi-head attention на каждую компоненту,
сборка прогноза суммированием  
Индексы для анализа и прогноза параметра F10.7 взяты с сайта  
World Data Center	Emblem of the WDC for STP for Solar-Terrestrial Physics Moscow, Russia http://www.wdcb.ru/stp/data/solar.act/sunspot/SILSO/ver2/SN_d/SN_d_tot_V2.0.txt  
Link to the source: National Centers for Environmental Information, NOAA U.S.Department of Commerce  

Структура проекта:

f107_forecast/  
├── requirements.txt  
├── config.py  
├── data/  
│   └── f107_monthly.csv        # положите сюда свои данные  
├── src/  
│   ├── preprocessing.py        # загрузка, сглаживание, декомпозиция  
│   ├── dataset.py              # скользящие окна, нормировка, split  
│   ├── model.py                # LSTM + MultiheadAttention  
│   ├── train.py                # обучение по компонентам  
│   ├── predict.py              # сборка долгосрочного прогноза  
│   ├── plot_forecast.py        # графическое отображение прогноза  
│   └── evaluate.py             # оценка модели  
└── checkpoints/                # веса моделей появятся тут  



Запуск  
bash  
pip install -r requirements.txt  
python -m src.train        # обучает модель на каждую компоненту  
python -m src.predict      # собирает прогноз и пишет CSV  
python -m src.plot_forecast  
python -m src.evaluate  

Графическое отображение прогноза индекса F10.7  

![Графическое отображение прогноза индекса F10.7](checkpoints/forecast.png)  

Оценка качества модели прогноза индекса F10.7  

![Оценка качества модели прогноза индекса F10.7](checkpoints/evaluation.csv)  

#![Оценка модели](assets/evaluation_plot.png)

[Метрики](checkpoints/evaluation.csv)
