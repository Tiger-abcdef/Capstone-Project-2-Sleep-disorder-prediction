from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


def percent(at):
    return float(at.metric[0].value.rstrip("%"))


def start():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    return at


def test_app_loads_with_estimate():
    at = start()
    assert at.title[0].value.endswith("Sleep Disorder Risk Check")
    assert 0 < percent(at) < 100
    assert len(at.success) + len(at.error) == 1
    assert at.success and "No sleep disorder" in at.success[0].value  # default answers are low risk
    assert "Predicted class: **0**" in at.success[0].value


def test_less_sleep_and_worse_mood_raise_estimate():
    at = start()
    before = percent(at)
    at.number_input[1].set_value(4.5).run()  # sleep hours
    for i in range(6):
        at.select_slider(key=f"mood_{i}").set_value("Nearly every day")
    at.run()
    assert not at.exception
    assert percent(at) > before
    assert at.error, "a high-risk answer should be labelled 1"
    assert "Sleep disorder" in at.error[0].value and "Predicted class: **1**" in at.error[0].value


def test_unknown_measurements_disable_inputs_and_still_predict():
    at = start()
    at.checkbox[0].check().run()
    assert not at.exception
    assert all(n.disabled for n in at.number_input[2:])
    assert 0 < percent(at) < 100


def test_warns_when_blood_pressure_numbers_are_swapped():
    at = start()
    at.number_input[6].set_value(130).run()  # diastolic above systolic (120)
    assert any("bottom blood pressure" in w.value for w in at.warning)
