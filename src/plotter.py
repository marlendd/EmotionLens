import plotly.express as px
import numpy as np


class Plotter:
    def create_emotion_pie_chart(self, labels, values):
        # Преобразуем входные данные в списки
        labels = list(labels)  # Гарантируем, что labels — список
        values = list(values)  # Гарантируем, что values — список

        fig = px.pie(
            names=labels,
            values=values,
            title="Emotion Distribution"
        )
        return {
            "type": "pie",
            "data": {
                "labels": labels,
                "values": values
            }
        }