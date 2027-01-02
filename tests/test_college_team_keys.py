from training.predict import SportPredictor
from training.sample_data import load_sample_database
from training.team_keys import team_key

from betting_edge.data.team_names import fuzzy_match_team, names_refer_to_same_team


def test_cfbd_school_names_match_sample_college_football_keys():
    assert team_key("Appalachian State", "college_football") == team_key("App State", "college_football")
    assert team_key("Hawaii", "college_football") == team_key("Hawai'i", "college_football")
    assert team_key("San Jose State", "college_football") == team_key("San José State", "college_football")
    assert team_key("Connecticut", "college_football") == team_key("UConn", "college_football")
    assert team_key("UMass", "college_football") == team_key("Massachusetts", "college_football")
    assert team_key("Miami (FL)", "college_football") == team_key("Miami", "college_football")
    assert team_key("Miami (OH)", "college_football") != team_key("Miami", "college_football")
    assert team_key("Southern Mississippi", "college_football") == team_key("Southern Miss", "college_football")
    assert team_key("Louisiana-Monroe", "college_football") == team_key("UL Monroe", "college_football")
    assert team_key("FIU", "college_football") == team_key("Florida International", "college_football")
    assert team_key("Pitt", "college_football") == team_key("Pittsburgh", "college_football")


def test_cbbd_school_names_match_sample_basketball_keys():
    assert team_key("Duke", "basketball") == team_key("Duke Blue Devils", "basketball")
    assert team_key("Alabama", "basketball") == team_key("Alabama Crimson Tide", "basketball")
    assert team_key("Connecticut", "basketball") == team_key("UConn Huskies", "basketball")
    assert team_key("North Carolina", "basketball") == team_key("North Carolina Tar Heels", "basketball")
    assert team_key("Miami", "basketball") == team_key("Miami Hurricanes", "basketball")
    assert team_key("Miami (OH)", "basketball") == team_key("Miami (OH) RedHawks", "basketball")
    assert team_key("Alabama", "basketball") != team_key("Alabama State", "basketball")
    assert names_refer_to_same_team("Duke", "Duke Blue Devils", sport_type="basketball")
    assert names_refer_to_same_team("Appalachian State", "App State", sport_type="college_football")


def test_query_matching_resolves_api_and_sample_college_names():
    basketball_vocab = ["Duke Blue Devils", "Alabama Crimson Tide", "UConn Huskies"]
    football_vocab = ["App State", "Hawai'i", "UConn"]
    assert fuzzy_match_team("Duke", vocab=basketball_vocab, sport_type="basketball") == "Duke Blue Devils"
    assert fuzzy_match_team("Connecticut", vocab=basketball_vocab, sport_type="basketball") == "UConn Huskies"
    assert fuzzy_match_team("Appalachian State", vocab=football_vocab, sport_type="college_football") == "App State"


def test_api_college_names_see_sample_history(tmp_path):
    db_path = tmp_path / "college.db"
    load_sample_database(str(db_path))
    predictor = SportPredictor(db_path=str(db_path))

    basketball = {
        "sport_type": "basketball",
        "fixture": {"id": 1, "date": "2026-12-30"},
        "teams": {"home": {"name": "Duke"}, "away": {"name": "North Carolina"}},
    }
    college_football = {
        "sport_type": "college_football",
        "fixture": {"id": 2, "date": "2026-12-30"},
        "teams": {"home": {"name": "Appalachian State"}, "away": {"name": "Alabama"}},
    }
    assert predictor.has_sufficient_history(basketball) is True
    assert predictor.has_sufficient_history(college_football) is True
