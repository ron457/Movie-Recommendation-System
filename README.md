# Interactive Movie Recommender

Search for a movie in Google Colab and get up to **10 recommendations** based on similarities in the catalog’s movie metadata. If a title is misspelled or incomplete, the notebook offers clickable suggestions so you can choose the movie you meant. Each result shows its similarity score, genre, average rating, and rating count.

## Run in Google Colab

1. Open the recommender code in a Google Colab notebook.
2. Upload your prepared `processed_movies.csv` to `My Drive/movie_archive/processed_output/`. If you use another location, update `data_path` and `output_path` in the paths section.
3. Run the notebook from the top and authorize the Google Drive mount. It loads the catalog, builds the similarity matrix, and displays a **Movie** text box.
4. Enter a title and click **Search Recommendations**. An exact match opens the results immediately. Otherwise, select one of up to five suggested titles. For a first run, use a title copied directly from your CSV, including its year if present.

The code uses Python, pandas, NumPy, scikit-learn, ipywidgets, and IPython. The Drive mount and interactive DataFrame formatter use Colab-specific modules.

## Input data

The notebook starts from a processed CSV. It expects these six columns:

| Column | How the notebook uses it |
| --- | --- |
| `movieId` | Identifies a movie and removes duplicate records. |
| `title` | Matches the search text and labels recommendations. |
| `genres` | Displays genres alongside each result. |
| `avg_rating` | Displays the average viewer rating. |
| `num_ratings` | Filters recommendations by the number of ratings received. |
| `metadata` | Supplies the text used to compute similarity. Include the descriptive terms you want the model to compare. |

Use distinct, nonempty title labels for lookup. Including the release year can distinguish movies with the same name. The code trims text fields, drops records with empty metadata, and converts missing or invalid rating values to zero.

## How recommendations work

**Find the title.** Exact lookup is case-sensitive. When it misses, Python’s `difflib.get_close_matches` compares the query with catalog titles and offers up to five matches at a cutoff of `0.5`. This step only selects the starting movie.

**Compare the movies.** Scikit-learn’s `TfidfVectorizer` converts the metadata into weighted single words and two-word phrases. It removes English stop words and keeps terms found in at least two movie records. The notebook uses `linear_kernel` on the L2-normalized TF-IDF vectors to compute cosine similarity.

**Build the result table.** Candidates are sorted by descending similarity. The code skips the first ranked entry, then collects up to 10 movies with at least 20 ratings each. The average rating is shown for context. A higher similarity score means the metadata is more alike.

## Files saved to Google Drive

All generated files go to `/content/drive/MyDrive/movie_archive/processed_output/` by default.

| File | Contents | When written |
| --- | --- | --- |
| `recommender_base_data.csv` | Cleaned catalog used for recommendations, including metadata | On initialization |
| `movie_lookup.csv` | Movie IDs, titles, genres, average ratings, and rating counts | On initialization |
| `user_movie_recommendations.csv` | Search text, matched title, recommended titles, scores, genres, and ratings | After a search returns results |

Each successful search overwrites the previous recommendations CSV. An empty search result leaves the last successful export in place.

## Configuration and limits

- Change `top_n=10` and `min_ratings=20` in `handle_exact_or_best_match` to adjust the result count or minimum number of ratings. If you change `top_n`, update the fixed “Top 10” table caption too.
- With `min_df=2`, a small test catalog needs descriptive terms shared by at least two movies. If vectorization fails because no terms survive, add overlapping metadata or lower `min_df` to `1`.
- The notebook computes a dense movie-by-movie similarity matrix in memory. Doubling the catalog size roughly quadruples the memory required for that matrix.
- Movies with identical metadata can tie for first place. Because the code skips the first ranked entry, the searched movie can appear in results in a tie. Excluding the selected movie by index would resolve this edge case.
