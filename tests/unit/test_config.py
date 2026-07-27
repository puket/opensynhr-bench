from opensynhr.config import load_scenario

def test_baseline_config():
    c=load_scenario('configs/scenarios/S01_baseline.yaml')
    assert c.scenario_id=='S01'
    assert len(c.seeds)==5
